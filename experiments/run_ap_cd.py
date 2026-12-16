"""Classification tasks of the Attention-Patching paper (arXiv 2611.30690): comparison,
ablation of our design choices, and a mixed-task setting with distractors.

A unit is a context and a set of queries. Single-task unit: the context is one task's
demonstrations (five per class) and queries come from that task. Mixed unit: the context
holds the demonstrations of several tasks; queries come from those tasks and from tasks
with no demonstrations in the context. A query is a filled template; the answer is one
label word scored with one forward pass over the query task's own label words. Prompts are
plain text completions starting with the model's start token.

Closed-form arms (reported at full strength and at a strength chosen on validation data):
  ap           layers fitted in order, on the model WITHOUT the context with earlier patches
               active; ridge regression from the attention sub-block's pre-projection features
               to the change the context makes at the output projection; gold answers in the
               calibration sequences. One pass with the context plus one per layer without it.
               This is the procedure of the Attention-Patching paper as we implemented it.
  ap-teacher   the same with the model's own in-context answer in place of the gold answer.
  ridge1       single pass: each layer fitted independently on the pass WITH the context, the
               context hidden from attention in a replay of the attention sub-block; same
               features, same matrix, same ridge solve; the model's own answers.
Trained arms (low-rank updates, Adam, per-block loss; see offline_lora.py):
  local/attn_o   single pass, attention output projection only
  local/attn     single pass, all four attention projections
  local/mlp      single pass, MLP matrices
  local/all      single pass, attention and MLP (our method)
  local+own25/all, localown/all, global/all   with a second pass on 25% / every request, and
               full backpropagation through the model without the context.

Reported per unit and bucket (queries from tasks in the context / from other tasks):
accuracy, agreement with the in-context model, KL to it at the answer position.

    python run_ap_cd.py --model <path> --out <dir> [--shard 0 --shards 2]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

import cd_core
import offline_lora as R
from cd_core import Prompt, build_prompt, decoder_layers
from cd_core import generate

HERE = Path(__file__).parent
ALPHAS = [0.001] + [round(0.1 * k, 1) for k in range(1, 11)]
TASKS = ["ag_news", "sst2", "trec", "csqa", "piqa", "sst5", "mr", "mrpc", "cb", "copa", "creak", "ai2sci"]
MIXED = {"mix1": (["sst2", "trec", "copa", "creak"], ["mr", "piqa", "ag_news"]),
         # Contexts must stay well under Gemma-2's 4,096-token sliding attention window.
         "mix2": (["sst5", "piqa", "mr", "creak"], ["sst2", "copa", "csqa"])}
R.SITES["attn_o"] = ["self_attn.o_proj"]


class Stop(Exception):
    pass


class Ridge:
    """Sufficient statistics for an affine least-squares map z (d_in) -> y (d_out)."""

    def __init__(self, d_in: int, d_out: int, device):
        self.n = 0
        self.sz = torch.zeros(d_in, dtype=torch.double, device=device)
        self.sy = torch.zeros(d_out, dtype=torch.double, device=device)
        self.G = torch.zeros(d_in, d_in, dtype=torch.double, device=device)
        self.C = torch.zeros(d_in, d_out, dtype=torch.double, device=device)

    def add(self, z: torch.Tensor, y: torch.Tensor) -> None:
        z, y = z.double(), y.double()
        self.n += z.shape[0]
        self.sz += z.sum(0)
        self.sy += y.sum(0)
        self.G += z.T @ z
        self.C += z.T @ y

    def solve(self, rho: float) -> tuple[torch.Tensor, torch.Tensor]:
        mz, my = self.sz / self.n, self.sy / self.n
        Gc = self.G / self.n - torch.outer(mz, mz)
        Cc = self.C / self.n - torch.outer(mz, my)
        W = torch.linalg.solve(Gc + rho * torch.eye(Gc.shape[0], dtype=Gc.dtype, device=Gc.device), Cc)   # (d_in, d_out)
        return W, my - mz @ W


@contextmanager
def active_patch(model, patches, flag: dict):
    """The adapter, active while flag['on'] is true."""
    handles = []
    for proj, (W, b) in zip(projections(model), patches):
        handles.append(proj.register_forward_hook(
            lambda mod, args, out, W=W, b=b: out + (args[0] @ W + b) if flag["on"] else None))
    try:
        yield
    finally:
        for h in handles:
            h.remove()


def projections(model):
    return [layer.self_attn.o_proj for layer in decoder_layers(model)]


@contextmanager
def patched(model, patches, alpha: float):
    """Add alpha * (z W + b) to each patched layer's attention output projection."""
    handles = []
    for proj, patch in zip(projections(model), patches):
        if patch is None:
            continue
        W, b = patch

        def add(mod, args, out, W=W, b=b):
            return out + alpha * (args[0] @ W + b)

        handles.append(proj.register_forward_hook(add))
    try:
        yield
    finally:
        for h in handles:
            h.remove()


@torch.no_grad()
def fit_sequential(model, with_ctx: list[Prompt], rho: float, dtype) -> list:
    """Attention-Patching procedure. `with_ctx` prompts hold context, query and answer; the query
    and answer positions are those from `end` on. Returns one (W, b) per layer."""
    device = next(model.parameters()).device
    projs = projections(model)
    targets = []                 # per prompt, per layer: the output projection's output with the context
    for prompt in with_ctx:
        got, handles = {}, []
        for i, proj in enumerate(projs):
            handles.append(proj.register_forward_hook(lambda m, a, out, i=i: got.__setitem__(i, out[0, prompt.end:].float().cpu())))
        x = torch.tensor([prompt.ids], device=device)
        model.model(input_ids=x, attention_mask=torch.ones_like(x), use_cache=False)
        for h in handles:
            h.remove()
        targets.append([got[i] for i in range(len(projs))])
    patches: list = [None] * len(projs)
    for layer, proj in enumerate(projs):
        stats = Ridge(proj.in_features, proj.out_features, device)
        for prompt, target in zip(with_ctx, targets):
            bare = torch.tensor([prompt.without_instruction()], device=device)
            seen = {}

            def grab(mod, args, out):
                seen["z"], seen["o"] = args[0][0, prompt.start:], out[0, prompt.start:]
                raise Stop

            handle = proj.register_forward_hook(grab, prepend=True)
            try:
                with patched(model, patches, 1.0):
                    model.model(input_ids=bare, attention_mask=torch.ones_like(bare), use_cache=False)
            except Stop:
                pass
            finally:
                handle.remove()
            stats.add(seen["z"], target[layer].to(device) - seen["o"])
        W, b = stats.solve(rho)
        patches[layer] = (W.to(dtype), b.to(dtype))
    return patches


@torch.no_grad()
def fit_single_pass(model, with_ctx: list[Prompt], rho: float, dtype) -> list:
    """Same features, matrix and solve as `fit_sequential`, but from the pass WITH the context
    only: each attention sub-block is replayed on the input it received with the context
    hidden, and the patch is fitted to the difference at the output projection. Layers are
    independent; the model is never run without the context."""
    device = next(model.parameters()).device
    projs = projections(model)
    stats = [Ridge(p.in_features, p.out_features, device) for p in projs]
    for prompt in with_ctx:
        full, handles = {}, []
        for i, proj in enumerate(projs):
            handles.append(proj.register_forward_hook(lambda m, a, out, i=i: full.__setitem__(i, out[0])))
        _, calls, _ = R.instructed_pass(model, prompt, need_logits=False)
        for h in handles:
            h.remove()
        keep = R.kept(prompt, device)[prompt.start:]          # query and answer positions
        every = R.kept(prompt, device)
        for i, (layer, proj) in enumerate(zip(decoder_layers(model), projs)):
            seen = {}
            handle = proj.register_forward_hook(lambda m, a, out, seen=seen: seen.update(z=a[0][0], o=out[0]))
            try:
                R.replay(layer, calls[i][0], calls[i][1], every)
            finally:
                handle.remove()
            cut = every.numel() - keep.numel()                 # drop the shared start token
            stats[i].add(seen["z"][cut:], full[i][keep] - seen["o"][cut:])
    return [(W.to(dtype), b.to(dtype)) for W, b in (s.solve(rho) for s in stats)]


@torch.no_grad()
def answer_logits(model, ids: list[int]) -> torch.Tensor:
    device = next(model.parameters()).device
    x = torch.tensor([ids], device=device)
    return R.head_logits(model, x, slice(-1, None))[0].float().cpu()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--model", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--dtype", default="float32")
    p.add_argument("--data", default="ap_tasks_options_s42_stream.jsonl", help="file in data/ written by build_ap_tasks.py")
    p.add_argument("--join", default="\\n\\n", help="separator between demonstrations and before the query (escape sequences allowed)")
    p.add_argument("--tasks", nargs="*", default=TASKS, help="single-task units")
    p.add_argument("--mixed", nargs="*", default=[], help=f"mixed-task units, from {sorted(MIXED)}")
    p.add_argument("--test-limit", type=int, default=500)
    p.add_argument("--held-limit", type=int, default=50, help="training queries per task that has no demonstrations in the context")
    p.add_argument("--rho", type=float, default=1e-3)
    p.add_argument("--epochs", type=int, default=4, help="passes over the training queries for the trained arms")
    p.add_argument("--same-stream", action="store_true", help="fit on the request stream of run_online_cd.py (data file with `stream` rows)")
    p.add_argument("--stream-limit", type=int, default=1000)
    p.add_argument("--rank", type=int, default=32)
    p.add_argument("--closed", nargs="*", default=["ap"], help="closed-form arms: ap, ap-teacher, ridge1")
    p.add_argument("--arms", nargs="*", default=["local/all:3e-4:0", "local+own25/all:3e-4:0", "global/all:5e-5:0"])
    p.add_argument("--baselines-only", action="store_true", help="zero-shot and in-context only")
    p.add_argument("--cache-dir", type=Path)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    cd_core.OVERRIDE["name"] = "raw"
    join = args.join.encode().decode("unicode_escape")
    cd_core.JOIN["text"] = join
    if args.baselines_only:
        args.closed, args.arms = [], []
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = cd_core.load_tokenizer(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=getattr(torch, args.dtype)).to(device).eval()
    for param in model.parameters():
        param.requires_grad_(False)
    dtype = next(model.parameters()).dtype
    data: dict = defaultdict(lambda: defaultdict(list))
    for line in (HERE / "data" / args.data).read_text().splitlines():
        row = json.loads(line)
        data[row["task"]][row["role"]].append(row)
    ids_of = {}
    for task in data:
        labels = sorted({r["label"] for r in data[task]["demo"]})
        ids_of[task] = {lab: tok(" " + lab, add_special_tokens=False)["input_ids"][0] for lab in labels}
        assert len(set(ids_of[task].values())) == len(labels), f"{task}: label words must start with distinct tokens"
    switch = R.Switch()
    rows: list[dict] = []

    def emit(row: dict) -> None:
        rows.append(row)
        (args.out / f"ap.s{args.shard}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        cells = "  ".join(f"{b}: acc={v['acc']:.3f} agree={v['agree']:.3f} kl={v['kl']:.3f}" for b, v in row["buckets"].items())
        extra = " ".join(f"{k}={row[k]}" for k in ("alpha", "lr", "seed", "epoch", "seconds", "context_tokens") if row.get(k) is not None)
        print(f"[{row['unit']}] {row['arm']:24s} {cells} {extra}", flush=True)

    units = [(t, [t], []) for t in args.tasks] + [(m, *MIXED[m]) for m in args.mixed]
    for unit, ctx_tasks, held_tasks in units[args.shard::args.shards]:
        t_start = time.time()
        demos = [r for t in ctx_tasks for r in data[t]["demo"]]
        random.Random(0).shuffle(demos)
        block = join.join(f"{r['prompt']} {r['label']}" for r in demos)
        per_task = args.test_limit if len(ctx_tasks) == 1 else min(args.test_limit, 150)
        test = [(t, r) for t in ctx_tasks + held_tasks for r in data[t]["test"][:per_task]]

        def cached(tag: str, prompts: list[list[int]], make):
            key = hashlib.sha256(json.dumps([args.model, args.dtype, tag, prompts]).encode()).hexdigest()[:24]
            path = args.cache_dir / f"{key}.ap.pt" if args.cache_dir else None
            if path and path.is_file():
                return torch.load(path)
            value = make()
            if path:
                torch.save(value, path)
            return value

        test_ctx = [build_prompt(tok, block, r["prompt"]).ids for _, r in test]
        test_bare = [build_prompt(tok, None, r["prompt"]).ids for _, r in test]
        teacher = cached("teacher", test_ctx, lambda: torch.stack([answer_logits(model, ids) for ids in test_ctx]))

        def predict(logits: torch.Tensor, task: str) -> int:
            cand = torch.tensor(list(ids_of[task].values()))
            return cand[logits[cand].argmax()].item()

        def score(logits: torch.Tensor) -> dict:
            agg = defaultdict(lambda: defaultdict(float))
            for (task, row), t_log, s_log in zip(test, teacher, logits):
                pred, t_pred = predict(s_log, task), predict(t_log, task)
                lt, ls = t_log.double().log_softmax(-1), s_log.double().log_softmax(-1)
                b = agg["in_context" if task in ctx_tasks else "held_out"]
                b["n"] += 1
                b["acc"] += pred == ids_of[task][row["label"]]
                b["agree"] += pred == t_pred
                b["kl"] += (lt.exp() * (lt - ls)).sum().item()
            return {k: {m: v[m] / v["n"] for m in ("acc", "agree", "kl")} | {"n": int(v["n"])} for k, v in agg.items()}

        def student(ids_list: list[list[int]]) -> torch.Tensor:
            return torch.stack([answer_logits(model, ids) for ids in ids_list])

        emit({"unit": unit, "arm": "in-context", "buckets": score(teacher), "context_tokens": len(tok(block)["input_ids"])})
        emit({"unit": unit, "arm": "zero-shot", "buckets": score(student(test_bare))})

        calib = [(t, r) for t in ctx_tasks for r in data[t]["calib"]]
        stream = calib + [(t, r) for t in held_tasks for r in data[t]["calib"][: args.held_limit]]
        if args.same_stream:
            # Exactly the requests run_online_cd.py serves for this unit (same rows, same seed, same cap), so that the
            # offline procedures and the online fit are compared on the same data. No labels are used: the sequential
            # procedure gets the in-context model's own answers (`ap-teacher`).
            stream = [(t, r) for t in ctx_tasks + held_tasks for r in data[t]["calib"] + data[t].get("stream", [])]
            random.Random(f"{unit}-0").shuffle(stream)
            stream = stream[: args.stream_limit]
        train: list[Prompt] = []
        if args.arms or any(c in args.closed for c in ("ap-teacher", "ridge1")):
            queries = [build_prompt(tok, block, r["prompt"]) for _, r in stream]
            answers = cached("answers", [q.ids for q in queries],
                             lambda: [a[:1] for a in generate(model, tok, [q.ids for q in queries], 1, 4, quiet=True)])
            train = [build_prompt(tok, block, r["prompt"], a or [tok.eos_token_id]) for (_, r), a in zip(stream, answers)]
        val = [(t, r) for t in ctx_tasks for r in data[t]["val"][: 100 if len(ctx_tasks) == 1 else 40]]
        val_bare = [build_prompt(tok, None, r["prompt"]).ids for _, r in val]

        for name in args.closed:
            t0 = time.time()
            if name == "ap":
                patches = fit_sequential(model, [build_prompt(tok, block, r["prompt"], [ids_of[t][r["label"]]]) for t, r in calib], args.rho, dtype)
            elif name == "ap-teacher":
                patches = fit_sequential(model, train if args.same_stream else train[: len(calib)], args.rho, dtype)
            else:
                patches = fit_single_pass(model, train, args.rho, dtype)
            best = (-1.0, ALPHAS[0])
            for alpha in ALPHAS:
                with patched(model, patches, alpha):
                    logits = student(val_bare)
                acc = sum(predict(s, t) == ids_of[t][r["label"]] for (t, r), s in zip(val, logits)) / len(val)
                if acc > best[0]:
                    best = (acc, alpha)
            with patched(model, patches, 1.0):
                emit({"unit": unit, "arm": f"{name} (full strength)", "buckets": score(student(test_bare)), "alpha": 1.0,
                      "seconds": round(time.time() - t0)})
            with patched(model, patches, best[1]):
                emit({"unit": unit, "arm": f"{name} (tuned)", "buckets": score(student(test_bare)), "alpha": best[1]})
            del patches
            torch.cuda.empty_cache()

        for spec in args.arms:
            arm, lr, seed = spec.split(":")
            lr, seed = float(lr), int(seed)
            mode, site = arm.split("/")
            base, *flags = mode.split("+")
            own = next((int(f[3:]) / 100 for f in flags if f.startswith("own")), 0.0)

            def step(prompt: Prompt) -> float:
                if base == "localown" or (own and random.random() < own):
                    return R.own_input_step(model, prompt, switch, opt)
                if base == "global":
                    return R.global_step(model, prompt, switch, opt)
                return R.local_step(model, prompt, switch, opt, sens=False, opts=frozenset(flags))

            random.seed(seed)
            t0 = time.time()
            with R.lora(model, R.SITES[site], args.rank, switch, None, seed) as params:
                opt = torch.optim.Adam(params, lr=lr)
                for epoch in range(1, args.epochs + 1):
                    order = list(train)
                    random.shuffle(order)
                    for q in order:
                        with torch.enable_grad():
                            step(q)
                    if epoch in (1, args.epochs):
                        switch.on = True
                        try:
                            logits = student(test_bare)
                        finally:
                            switch.on = False
                        emit({"unit": unit, "arm": arm, "buckets": score(logits), "lr": lr, "seed": seed, "epoch": epoch,
                              "requests_seen": epoch * len(train), "seconds": round(time.time() - t0)})
            torch.cuda.empty_cache()
        print(f"[{unit}] done in {time.time() - t_start:.0f}s", flush=True)


if __name__ == "__main__":
    main()
