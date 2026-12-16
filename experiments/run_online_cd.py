"""Online context distillation from the serving pass alone.


The masking-only fit uses one serving pass. The ownNN variants also sample
NN percent of requests for a document-free pass. Use --prox for direct updates.

What is recorded, per layer and per query position i (positions after the context):
  a[h, i, j]   attention weights of head h (the pass must use the eager attention path)
  v[j, h]      per-head value vectors
  z[i, h]      the attention result before the output projection, sum_j a[h, i, j] v[j, h]
From these, exactly:
  z_rest[i, h] = (z[i, h] - sum_{j in context} a[h, i, j] v[j, h]) / (1 - sum_{j in context} a[h, i, j])
which is what the attention step would have produced had the context been hidden, and
  d[i] = W_O (z[i] - z_rest[i])
which is the context's contribution at that layer. The adapter is the affine map z_rest -> d
that minimises the squared error over everything served so far (ridge regression, kept as
running sums, so the solution after n requests is the batch solution on those n requests).

Units, prompts and scoring are those of run_ap_cd.py. The stream is the unit's calibration
and stream rows in random order; mixed units interleave tasks whose demonstrations are in the
context with tasks that have none.

    python run_online_cd.py --model <path> --out <dir> --data ap_tasks_options_s42_stream.jsonl
"""
from __future__ import annotations

import argparse
import json
import random
import time
from collections import defaultdict
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

import cd_core
import run_ap_cd as A
from cd_core import Prompt, build_prompt, decoder_layers

HERE = Path(__file__).parent


class Stats:
    """Running sums for a weighted affine least-squares map z -> y. The ridge strength is
    rho + lam / (total weight), relative to the per-token covariance: strong while little has
    been seen, tending to rho."""

    dtype = torch.double        # precision of the running sums; the solve is always in double

    def __init__(self, d_in: int, d_out: int, device):
        self.n = 0.0
        self.sz = torch.zeros(d_in, dtype=self.dtype, device=device)
        self.sy = torch.zeros(d_out, dtype=self.dtype, device=device)
        self.G = torch.zeros(d_in, d_in, dtype=self.dtype, device=device)
        self.C = torch.zeros(d_in, d_out, dtype=self.dtype, device=device)

    def add(self, z: torch.Tensor, y: torch.Tensor, w: torch.Tensor | None = None) -> None:
        dev = self.G.device                                          # the sums may live on another GPU than the model
        z, y = z.to(dev, self.dtype), y.to(dev, self.dtype)
        w = torch.ones(z.shape[0], dtype=self.dtype, device=dev) if w is None else w.to(dev, self.dtype)
        zw = z * w[:, None]
        self.n += w.sum().item()
        self.sz += zw.sum(0)
        self.sy += (y * w[:, None]).sum(0)
        self.G += zw.T @ z
        self.C += zw.T @ y

    def variance(self) -> float:
        """Mean variance of the features seen so far."""
        return (self.G.diagonal().double() / self.n - (self.sz.double() / self.n) ** 2).mean().clamp_min(1e-12).item()

    def solve(self, rho: float, lam: float, relative: bool = False, noise: float | None = None,
              scale: float | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """With `relative`, the strength is in units of this layer's mean feature variance, so
        that one setting carries across layers and models whose features differ in scale."""
        mz, my = self.sz.double() / self.n, self.sy.double() / self.n
        Gc = self.G.double() / self.n - torch.outer(mz, mz)
        Cc = self.C.double() / self.n - torch.outer(mz, my)
        eye = torch.eye(Gc.shape[0], dtype=Gc.dtype, device=Gc.device)
        var = Gc.diagonal().mean().clamp_min(1e-12)
        if scale is not None:          # one strength for every layer, in units of a reference variance
            strength = (rho + lam / self.n) * scale
        elif noise is not None:        # rho times the measured feature mismatch; the decaying part in units of the variance
            strength = rho * noise + lam / self.n * var
        else:
            strength = (rho + lam / self.n) * (var if relative else 1.0)
        W = torch.linalg.solve(Gc + strength * eye, Cc)
        return W, my - mz @ W


@torch.no_grad()
def own_pass(model, prompt: Prompt, patches: list):
    """A second forward pass, WITHOUT the context and with the current adapter on. Returns, per
    layer and at the positions after the shared prefix, the feature entering the output
    projection and that projection's own (unadapted) output."""
    device = next(model.parameters()).device
    seen: list = [None] * len(decoder_layers(model))
    handles = [proj.register_forward_hook(lambda m, a, out, i=i: seen.__setitem__(i, (a[0][0, prompt.start:], out[0, prompt.start:])), prepend=True)
               for i, proj in enumerate(A.projections(model))]
    try:
        ids = torch.tensor([prompt.without_instruction()], device=device)
        with A.patched(model, patches, 1.0):
            model.model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False)
    finally:
        for h in handles:
            h.remove()
    return seen


@torch.no_grad()
def serving_pass(model, prompt: Prompt):
    """One forward pass with the context. Returns the logits at the last position and, per
    layer, the recorded quantities at the positions after the context:
      z_rest  attention result before the output projection had the context been hidden
      d       the context's contribution after the output projection
      a_out   the output projection's recorded output
      x       the value projection's input at the tokens that are not context
      w       attention weights on those tokens, renormalised without the context (heads, Tq, Tk)"""
    device = next(model.parameters()).device
    heads = model.config.num_attention_heads
    s, e = prompt.start, prompt.end
    keep = torch.tensor(list(range(s)) + list(range(e, len(prompt.ids))), device=device)
    feats: list = [None] * len(decoder_layers(model))
    handles = []
    for i, layer in enumerate(decoder_layers(model)):
        attn, got = layer.self_attn, {}
        handles.append(attn.v_proj.register_forward_hook(lambda m, a, out, got=got: got.update(v=out[0], x=a[0][0])))
        handles.append(attn.o_proj.register_forward_hook(lambda m, a, out, got=got: got.update(z=a[0][0], a_out=out[0])))

        def split(mod, args, out, got=got, i=i):
            if out[1] is None:
                raise RuntimeError("the attention module returned no weights; load the model with attn_implementation='eager'")
            probs = out[1][0]                                        # (heads, T, T)
            dh = mod.o_proj.in_features // heads
            v = got["v"][s:e]                                        # context tokens' values
            v = v.view(v.shape[0], -1, dh)
            v = v.repeat_interleave(heads // v.shape[1], dim=1)      # shared key/value heads
            a = probs[:, e:, s:e].to(v.dtype)                        # (heads, Tq, Tc)
            z = got["z"][e:].view(-1, heads, dh)                     # (Tq, heads, dh)
            z_ctx = torch.einsum("hqc,chd->qhd", a, v)
            rest = (1.0 - a.sum(-1)).clamp_min(1e-6)                 # (heads, Tq)
            z_rest = (z - z_ctx) / rest.T[..., None]
            d = torch.nn.functional.linear((z - z_rest).flatten(1), mod.o_proj.weight)
            feats[i] = {"z_rest": z_rest.flatten(1), "d": d, "a_out": got["a_out"][e:].clone(), "x": got["x"][keep],
                        "mass": a.sum(-1).mean(0),               # share of attention on the context, per position
                        "w": probs[:, e:][:, :, keep].to(v.dtype) / rest[..., None]}
            got.clear()
            return (out[0], None, *out[2:])                          # do not keep T x T weights for every layer

        handles.append(attn.register_forward_hook(split))
    try:
        ids = torch.tensor([prompt.ids], device=device)
        # No output_attentions=True: the eager attention path hands its weights to the hook above
        # anyway, and with the flag the library also keeps every layer's T x T weights until the
        # pass ends (13 GB for Mistral-7B at 1,800 tokens).
        hidden = model.model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False).last_hidden_state
        logits = model.lm_head(hidden[0, -1]).float().cpu()          # any capping after this is monotonic
    finally:
        for h in handles:
            h.remove()
    return logits, feats


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--model", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--dtype", default="float32")
    p.add_argument("--data", default="ap_tasks_options_s42_stream.jsonl")
    p.add_argument("--join", default="\\n\\n")
    p.add_argument("--tasks", nargs="*", default=A.TASKS)
    p.add_argument("--mixed", nargs="*", default=[])
    p.add_argument("--test-limit", type=int, default=500)
    p.add_argument("--stream-limit", type=int, default=1000, help="requests served per unit")
    p.add_argument("--checkpoints", type=int, nargs="*", default=[1, 2, 5, 10, 25, 50, 100, 250, 500, 1000])
    p.add_argument("--configs", nargs="*", default=["plain:1e-3:0"],
                   help="ridge arms as <set>:<rho>:<lam>. A set is options joined by +: plain; last or lastK (the last position, "
                        "which predicts the answer, weighted like K times all others together, K=1 if omitted); mass (positions weighted by their attention on the context); "
                        "ownNN (plain, plus on NN%% of requests a second pass without the context and with the current "
                        "adapter on, whose features are fitted to the recorded outputs of the pass with the context)")
    p.add_argument("--relative", action="store_true", help="ridge strength in units of each layer's mean feature variance")
    p.add_argument("--prox", nargs="*", default=[],
                   help="arms with NO running sums, as <options>:<c>:<eta>. The only state is the adapter itself. After each "
                        "request, per layer: residual R = D - Z W on this request's positions, solve the small system "
                        "(Z Z' + lam I) A = R (positions x positions), W += eta Z' A. lam = c * features * running mean "
                        "feature variance of the last layer. Options joined by +: last (answer position weighted up), ownNN.")
    p.add_argument("--sum-dtype", default="float64", choices=["float64", "float32"], help="precision of the running sums")
    p.add_argument("--sweep", action="store_true",
                   help="at the end of each stream: evaluate the first configuration's adapter on subsets of layers, and "
                        "every configuration's adapter truncated to low rank")
    p.add_argument("--ranks", type=int, nargs="*", default=[4, 16, 64, 256, 1024])
    p.add_argument("--scale-last", action="store_true",
                   help="one ridge strength for all layers: rho times the mean feature variance of the LAST layer")
    p.add_argument("--stats-device", default=None, help="device for the running sums (default: the model's); "
                   "a 7B model in float32 and several sets of sums do not fit one 48 GB GPU together")
    p.add_argument("--refresh", type=int, default=25, help="requests between re-solves of the adapter used in own passes")
    p.add_argument("--stream-seed", type=int, default=0)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    cd_core.OVERRIDE["name"] = "raw"
    Stats.dtype = getattr(torch, args.sum_dtype)
    join = args.join.encode().decode("unicode_escape")
    cd_core.JOIN["text"] = join
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = cd_core.load_tokenizer(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=getattr(torch, args.dtype),
                                                 attn_implementation="eager").to(device).eval()
    for param in model.parameters():
        param.requires_grad_(False)
    dtype = next(model.parameters()).dtype
    data: dict = defaultdict(lambda: defaultdict(list))
    for line in (HERE / "data" / args.data).read_text().splitlines():
        row = json.loads(line)
        data[row["task"]][row["role"]].append(row)
    ids_of = {t: {lab: tok(" " + lab, add_special_tokens=False)["input_ids"][0]
                  for lab in sorted({r["label"] for r in data[t]["demo"]})} for t in data}
    rows: list[dict] = []

    def emit(row: dict) -> None:
        rows.append(row)
        (args.out / f"online.s{args.shard}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        cells = "  ".join(f"{b}: acc={v['acc']:.3f} agree={v['agree']:.3f} kl={v['kl']:.3f}" for b, v in row["buckets"].items())
        extra = " ".join(f"{k}={row[k]}" for k in ("set", "requests_seen", "rho", "lam", "lr", "loss", "served_acc", "second_passes", "seconds", "context_tokens") if row.get(k) is not None)
        print(f"[{row['unit']}] {row['arm']:14s} {cells} {extra}", flush=True)

    def predict(logits: torch.Tensor, task: str) -> int:
        cand = torch.tensor(list(ids_of[task].values()))
        return cand[logits[cand].argmax()].item()

    units = [(t, [t], []) for t in args.tasks] + [(m, *A.MIXED[m]) for m in args.mixed]
    for unit, ctx_tasks, held_tasks in units[args.shard::args.shards]:
        t_start = time.time()
        demos = [r for t in ctx_tasks for r in data[t]["demo"]]
        random.Random(0).shuffle(demos)
        block = join.join(f"{r['prompt']} {r['label']}" for r in demos)
        stream = [(t, r) for t in ctx_tasks + held_tasks for r in data[t]["calib"] + data[t]["stream"]]
        random.Random(f"{unit}-{args.stream_seed}").shuffle(stream)
        stream = stream[: args.stream_limit]
        per_task = args.test_limit if len(ctx_tasks) == 1 else min(args.test_limit, 150)
        test = [(t, r) for t in ctx_tasks + held_tasks for r in data[t]["test"][:per_task]]
        test_bare = [build_prompt(tok, None, r["prompt"]).ids for _, r in test]
        teacher = torch.stack([A.answer_logits(model, build_prompt(tok, block, r["prompt"]).ids) for _, r in test])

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

        def student() -> torch.Tensor:
            return torch.stack([A.answer_logits(model, ids) for ids in test_bare])

        emit({"unit": unit, "arm": "in-context", "buckets": score(teacher), "context_tokens": len(tok(block)["input_ids"])})
        emit({"unit": unit, "arm": "zero-shot", "buckets": score(student()), "requests_seen": 0})
        projs = A.projections(model)
        configs = [(c.split(":")[0], float(c.split(":")[1]), float(c.split(":")[2])) for c in args.configs]
        sets = {}                                                    # name -> running sums per layer, and state for own passes
        for name, rho, lam in configs:
            if name not in sets:
                make = lambda pr: Stats(pr.in_features, pr.out_features, args.stats_device or device)
                sets[name] = {"stats": [make(pr) for pr in projs], "rho": rho, "lam": lam,
                              "own": next((int(part[3:]) / 100 for part in name.split("+") if part.startswith("own")), 0.0),
                              "last": next((float(part[4:] or 1) for part in name.split("+") if part.startswith("last")), 0.0),
                              "mass": "mass" in name.split("+"), "patches": [None] * len(projs),
                              "passes": 0, "rng": random.Random(f"{unit}-{name}")}

        def solve(name: str, rho: float, lam: float) -> list:
            stats = sets[name]["stats"]
            scale = stats[-1].variance() if args.scale_last else None
            out = []
            for i, st in enumerate(stats):                           # (an earlier version read `i` from the enclosing scope here
                W, b = st.solve(rho, lam, args.relative, None, scale)
                out.append((W.to(dtype), b.to(dtype)))               # left on the statistics device; a 7B model has 2 GB of these per arm
            return out
        served_right, serve_seconds, ridge_seconds = 0, 0.0, 0.0
        prox = []                                                    # arms whose only state is the adapter
        for spec in args.prox:
            pname, c, eta = spec.split(":")
            parts = pname.split("+")
            prox.append({"name": pname, "c": float(c), "eta": float(eta), "last": "last" in parts, "passes": 0, "seconds": 0.0,
                         "own": next((int(x[3:]) / 100 for x in parts if x.startswith("own")), 0.0), "rng": random.Random(f"{unit}-{pname}"),
                         "q": (q := next((int(x[1:]) for x in parts if x[0] == "q" and x[1:].isdigit()), 0)),
                         "Q": [None] * len(projs), "buf": [[] for _ in projs], "avg": "avg" in parts, "dec": "dec" in parts, "steps": 0,
                         "warm": next((int(x[1:]) for x in parts if x[0] == "w" and x[1:].isdigit()), 5),
                         "W": [torch.zeros(pr.in_features + 1, q or pr.out_features, device=device) for pr in projs]})
        ref_var, ref_n = 0.0, 0                                      # running mean feature variance of the last layer

        def prox_patches(P: dict) -> list:
            s0 = ref_var ** 0.5
            Ws = P["Wavg"] if P["avg"] and P.get("Wavg") is not None else P["W"]     # the averaged iterate, once it exists
            if P["q"]:                                               # the adapter is A Q': d_in x q times q x d_out
                return [None if Q is None else ((W[:-1] @ Q.T).to(dtype), (s0 * W[-1] @ Q.T).to(dtype)) for W, Q in zip(Ws, P["Q"])]
            return [(W[:-1].to(dtype), (s0 * W[-1]).to(dtype)) for W in Ws]

        def prox_update(P: dict, Z: torch.Tensor, T: torch.Tensor, W: torch.Tensor, i: int = 0) -> None:
            """One closed-form step on this request's positions; Z features, T what the adapter should output.
            With the option qK the state is d_in x K: the targets are projected on K output directions taken from the
            targets of the first five requests (which are otherwise not used)."""
            if P["q"]:
                if P["Q"][i] is None:
                    P["buf"][i].append(T.float())
                    if len(P["buf"][i]) >= P["warm"] and sum(len(t) for t in P["buf"][i]) >= P["q"]:            # option wN: output directions from the first N requests (default 5)
                        P["Q"][i] = torch.linalg.svd(torch.cat(P["buf"][i]), full_matrices=False)[2][: P["q"]].T.contiguous()
                        P["buf"][i] = None
                    return
                T = T.float() @ P["Q"][i]
            Za = torch.cat([Z.float(), torch.full((Z.shape[0], 1), ref_var ** 0.5, device=Z.device)], 1)
            R = T.float() - Za @ W
            if P["last"]:
                w = torch.ones(Z.shape[0], device=Z.device)
                w[-1] = max(Z.shape[0] - 1, 1)
                Za, R = Za * w.sqrt()[:, None], R * w.sqrt()[:, None]
            K = (Za @ Za.T).double()
            K += P["c"] * Z.shape[1] * ref_var * torch.eye(K.shape[0], dtype=K.dtype, device=K.device)
            eta = P["eta"] / (1 + P["steps"] / 50) ** 0.5 if P["dec"] else P["eta"]     # "dec": step size falling with the requests seen
            W += eta * (Za.T @ torch.linalg.solve(K, R.double()).float())
        last = len(stream)
        marks = sorted({c for c in args.checkpoints if c < last} | {last})
        for n, (task, row) in enumerate(stream, 1):
            t0 = time.time()
            logits, feats = serving_pass(model, build_prompt(tok, block, row["prompt"]))
            serve_seconds += time.time() - t0
            t0 = time.time()
            prompt = build_prompt(tok, block, row["prompt"])
            if prox:
                t0 = time.time()
                ref_n += 1
                ref_var += (feats[-1]["z_rest"].float().var(0).mean().item() - ref_var) / ref_n
                for P in prox:
                    for i, (f, W) in enumerate(zip(feats, P["W"])):
                        prox_update(P, f["z_rest"], f["d"], W, i)
                    P["steps"] += 1
                    if P["avg"] and P["steps"] > 10:                 # "avg": uniform average of the iterates after the first ten requests
                        if P.get("Wavg") is None:
                            P["Wavg"] = [W.clone() for W in P["W"]]
                        else:
                            for Wa, W in zip(P["Wavg"], P["W"]):
                                Wa += (W - Wa) / (P["steps"] - 10)
                    if P["own"] and P["rng"].random() < P["own"]:
                        for i, (f, W, (z_own, out_own)) in enumerate(zip(feats, P["W"], own_pass(model, prompt, prox_patches(P)))):
                            if not P["q"] or P["Q"][i] is not None:
                                prox_update(P, z_own, f["a_out"] - out_own, W, i)
                        P["passes"] += 1
            for name, S in sets.items():
                for st, f in zip(S["stats"], feats):
                    w = None
                    if S["last"]:
                        w = torch.ones(f["d"].shape[0], device=device)
                        w[-1] = S["last"] * max(f["d"].shape[0] - 1, 1)
                    elif S["mass"]:
                        w = f["mass"]
                    st.add(f["z_rest"], f["d"], w)
                if S["own"] and S["rng"].random() < S["own"]:
                    live = [None if pt is None else (pt[0].to(device), pt[1].to(device)) for pt in S["patches"]]
                    pairs = own_pass(model, prompt, live)
                    del live
                    for st, f, (z_own, out_own) in zip(S["stats"], feats, pairs):
                        w = None
                        if S["last"]:
                            w = torch.ones(z_own.shape[0], device=device)
                            w[-1] = S["last"] * max(z_own.shape[0] - 1, 1)
                        st.add(z_own, f["a_out"] - out_own, w)        # what the adapter must add on the model's own features
                    S["passes"] += 1
                if S["own"] and n % args.refresh == 0:
                    S["patches"] = solve(name, S["rho"], S["lam"])
            ridge_seconds += time.time() - t0
            served_right += predict(logits, task) == ids_of[task][row["label"]]
            common = {"unit": unit, "requests_seen": n, "served_acc": round(served_right / n, 3), "serve_seconds": round(serve_seconds, 1)}
            if n in marks:
                for P in prox:
                    with A.patched(model, prox_patches(P), 1.0):
                        emit({**common, "arm": f"prox/{P['name']}", "buckets": score(student()), "rho": P["c"], "lr": P["eta"],
                              "second_passes": P["passes"] or None})
                for name, rho, lam in configs:
                    patches = [(W.to(device), b.to(device)) for W, b in solve(name, rho, lam)]
                    with A.patched(model, patches, 1.0):
                        emit({**common, "arm": f"ridge/{name}", "buckets": score(student()), "rho": rho, "lam": lam,
                              "second_passes": sets[name]["passes"] or None, "seconds": round(ridge_seconds, 1)})
                    del patches
            if n == last and args.sweep:
                L = len(projs)
                name, rho, lam = configs[0]
                full = [(W.to(device), b.to(device)) for W, b in solve(name, rho, lam)]
                ks = sorted({1, 2, 4, 8, L // 2, 3 * L // 4} - {0, L})
                subsets = [(f"last{k}", range(L - k, L)) for k in ks] + [(f"first{k}", range(k)) for k in ks]
                subsets += [("even", range(0, L, 2)), ("odd", range(1, L, 2)), ("middle", range(L // 4, 3 * L // 4))]
                for label, keep_layers in subsets:                   # layers are fitted independently, so a subset needs no refit
                    chosen = set(keep_layers)
                    with A.patched(model, [pt if i in chosen else None for i, pt in enumerate(full)], 1.0):
                        emit({**common, "arm": f"layers/{label}", "buckets": score(student()), "rho": rho, "lam": lam, "set": name})
                del full
                for name, rho, lam in configs:
                    solved = solve(name, rho, lam)                   # on the statistics device
                    parts = [torch.linalg.svd(W.double(), full_matrices=False) for W, _ in solved]
                    energy = [(S2.cumsum(0) / S2.sum()) for S2 in ((sv ** 2) for _, sv, _ in parts)]
                    need = lambda q: [int((e < q).sum().item()) + 1 for e in energy]
                    print(f"[{unit}] {name}: rank holding 90% of each layer's squared norm " + " ".join(map(str, need(0.90))), flush=True)
                    print(f"[{unit}] {name}: rank holding 99% of each layer's squared norm " + " ".join(map(str, need(0.99))), flush=True)
                    for r in args.ranks:
                        low = [((U[:, :r] * sv[:r]) @ Vh[:r]).to(device, dtype) for U, sv, Vh in parts]
                        with A.patched(model, [(W, b.to(device)) for W, (_, b) in zip(low, solved)], 1.0):
                            emit({**common, "arm": f"rank/{r}", "buckets": score(student()), "rho": rho, "lam": lam, "set": name})
                        del low
                    del parts, solved
        for name, S in sets.items():                                 # scale of the features, to read the ridge strength against
            var = [st.variance() for st in S["stats"]]
            print(f"[{unit}] {name}: mean feature variance per layer " + " ".join(f"{v:.2e}" for v in var), flush=True)
            break
        sets.clear()
        del prox
        torch.cuda.empty_cache()
        print(f"[{unit}] done in {time.time() - t_start:.0f}s", flush=True)


if __name__ == "__main__":
    main()
