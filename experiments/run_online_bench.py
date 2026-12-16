"""Online context distillation on known benchmarks with generated answers (data from build_bench.py).

A unit is a standing context (a document, or worked demonstrations) and a stream of requests,
each served once with the context in a chat prompt. From each serving pass the per-layer
running sums of run_online_cd.py are updated at the request and response positions; at
checkpoints the model answers the unit's test requests WITHOUT the context with the adapter
on. Reported per bucket (requests the context concerns / requests it does not): the
benchmark's metric against the gold answers, the same metric against the in-context model's
own answer, and the KL to the in-context model on its own responses.

Metrics: f1 (SQuAD token F1, best over gold answers), number (last number in the response
equals the gold answer). Sets of running sums and ridge strength as in run_online_cd.py.

    python run_online_bench.py --model <path> --out <dir> --data bench_squad.jsonl
"""
from __future__ import annotations

import argparse
import json
import random
import re
import time
from collections import defaultdict
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

import cd_core
import run_ap_cd as A
import run_online_cd as O
from cd_core import build_prompt, compare
from metrics import METRICS
from run_ap_cd import active_patch as patched
from cd_core import generate

HERE = Path(__file__).parent


@torch.no_grad()
def serving_pass_fast(model, prompt):
    """The quantities of run_online_cd.serving_pass that the fit needs (context-hidden feature
    `z_rest`, context contribution `d`, recorded output `a_out`, per layer, at the positions after
    the context) WITHOUT reading attention weights, so that it runs on the fused attention path
    and at context lengths where a T x T weight matrix per head does not fit.

    One contextual forward records each attention module's inputs and each output projection's
    output. Then, per layer, the attention module alone is called once more on the tokens that are
    not context (the short prefix, the request and the answer), with its recorded inputs: the
    softmax over the remaining keys is exactly the renormalised attention of Equation 1. This is
    the "second small attention call" an inference engine would make; it costs one attention
    step over the non-context tokens per layer and does not grow with the context length."""
    device = next(model.parameters()).device
    s, e = prompt.start, prompt.end
    keep = torch.tensor(list(range(s)) + list(range(e, len(prompt.ids))), device=device)
    layers = O.decoder_layers(model)
    calls, full, handles = {}, {}, []
    for i, layer in enumerate(layers):
        handles.append(layer.self_attn.register_forward_pre_hook(
            lambda mod, a, kw, i=i: calls.__setitem__(i, (a, kw)), with_kwargs=True))
        handles.append(layer.self_attn.o_proj.register_forward_hook(lambda mod, a, out, i=i: full.__setitem__(i, out[0, e:])))
    try:
        ids = torch.tensor([prompt.ids], device=device)
        hidden = model.model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False).last_hidden_state
        logits = model.lm_head(hidden[0, -1]).float().cpu()
    finally:
        for h in handles:
            h.remove()
    n, feats = keep.numel(), []
    for i, layer in enumerate(layers):
        a, kw = calls[i]
        a, kw = list(a), dict(kw)
        if a:
            a[0] = a[0][:, keep]
            h0 = a[0]
        else:
            kw["hidden_states"] = kw["hidden_states"][:, keep]
            h0 = kw["hidden_states"]
        kw["attention_mask"] = torch.full((n, n), torch.finfo(h0.dtype).min, dtype=h0.dtype, device=device).triu(1)[None, None]
        if kw.get("position_embeddings") is not None:
            kw["position_embeddings"] = tuple(x[:, keep] for x in kw["position_embeddings"])
        if kw.get("position_ids") is not None:
            kw["position_ids"] = kw["position_ids"][:, keep]
        if kw.get("cache_position") is not None:
            kw["cache_position"] = torch.arange(n, device=device)
        for key in ("past_key_value", "past_key_values"):
            if key in kw:
                kw[key] = None
        seen = {}
        hook = layer.self_attn.o_proj.register_forward_hook(lambda mod, x, out: seen.update(z=x[0][0, s:], o=out[0, s:]))
        try:
            layer.self_attn(*a, **kw)
        finally:
            hook.remove()
        feats.append({"z_rest": seen["z"], "d": full[i] - seen["o"], "a_out": full[i]})
    return logits, feats


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--model", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--data", default="bench_squad.jsonl")
    p.add_argument("--dtype", default="float32")
    p.add_argument("--template", default=None)
    p.add_argument("--units", type=int, default=None, help="use only the first N units")
    p.add_argument("--skip-units", type=int, default=0, help="skip this many units first")
    p.add_argument("--baselines-only", action="store_true", help="score the model with and without the context, then stop")
    p.add_argument("--test-limit", type=int, default=None, help="use only the first N test requests per bucket")
    p.add_argument("--show", type=int, default=0, help="print this many responses with and without the context")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--kl-stride", type=int, default=2)
    p.add_argument("--checkpoints", type=int, nargs="*", default=[10, 25, 50, 100, 250])
    p.add_argument("--configs", nargs="*", default=["plain:0.03:100", "resp:0.03:100", "resp+own10:0.0003:30", "resp+own25:0.0003:30"])
    p.add_argument("--refresh", type=int, default=25)
    p.add_argument("--offline", nargs="*", default=[], choices=["ap", "lora"],
                   help="offline pipelines fitted at each checkpoint on the requests logged so far, with their GPU time: ap = "
                        "Attention-Patching as we implement it (layers in order, one context-free pass over the log per layer with "
                        "the earlier patches on, full-width ridge); lora = a LoRA of the reduced shape (first --offline-layers "
                        "layers, rank --offline-rank, output projections) trained by backpropagation to the logged in-context "
                        "token distributions, stopped on a held-out tenth of the log")
    p.add_argument("--stream-limit", type=int, default=None, help="use only the first N stream requests")
    p.add_argument("--offline-layers", type=int, default=20)
    p.add_argument("--offline-rank", type=int, default=256)
    p.add_argument("--offline-lr", type=float, nargs="*", default=[1e-4, 3e-4])
    p.add_argument("--offline-epochs", type=int, default=20)
    p.add_argument("--prox", nargs="*", default=[],
                   help="arms whose only state is the adapter, updated once per request from that request's rows: "
                        "name:c:eta, name a '+' list of resp (weight decoded rows like the resp configuration), qK (rank-K: "
                        "output directions from the first requests), wN (that many warm-up requests, default 5), nob (no "
                        "intercept, i.e. a plain LoRA), preown / prebare (the step is taken in the metric of a fixed feature "
                        "second-moment matrix that is not part of the per-context state: preown from this stream's own features, an "
                        "oracle; preother from the stream served with another context (the next unit of the data file); prebare from the same requests run without any context), lK (only the first K layers), avg (average of the iterates), ownNN (context-free forward on NN%% "
                        "of requests), blkN (as the engine does it: rows of successive requests are pooled and one update is made "
                        "per N rows), fwX (decoded rows get the fixed weight X instead of the per-request one). E.g. resp+q256+nob:10:1")
    p.add_argument("--fast-recording", action="store_true",
                   help="record with a second small attention call per layer instead of reading attention weights; the model is "
                        "loaded on the fused attention path (not for Gemma-2, whose attention needs the eager path)")
    p.add_argument("--check-recording", type=int, default=0, help="compare the two recording paths on this many requests, then exit")
    p.add_argument("--layer-subsets", nargs="*", default=[], help="at the end of the stream, also evaluate the first configuration's "
                   "adapter on a subset of layers: firstK, lastK or midK (K layers). Layers are fitted independently, so no refit is needed.")
    p.add_argument("--export", default=None, help="e.g. first20r256: at the end of the stream, refit the first configuration without an "
                   "intercept (a plain LoRA has none), keep these layers at this rank, score it, and write it as a PEFT adapter "
                   "with the test prompts as token ids, for serving in an inference engine")
    p.add_argument("--stats-device", default=None)
    p.add_argument("--sum-dtype", default="float32", choices=["float64", "float32"])
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    cd_core.OVERRIDE["name"] = args.template
    O.Stats.dtype = getattr(torch, args.sum_dtype)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = cd_core.load_tokenizer(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=getattr(torch, args.dtype),
                                                 attn_implementation="sdpa" if args.fast_recording else "eager").to(device).eval()
    for param in model.parameters():
        param.requires_grad_(False)
    dtype = next(model.parameters()).dtype
    projs = A.projections(model)
    units = [json.loads(line) for line in (HERE / "data" / args.data).read_text().splitlines()][args.skip_units:][: args.units]
    rows: list[dict] = []

    def emit(row: dict) -> None:
        rows.append(row)
        (args.out / f"bench.s{args.shard}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        cells = "  ".join(f"{b}: gold={v['gold']:.3f} teacher={v['teacher']:.3f} kl={v.get('kl', float('nan')):.3f}" for b, v in row["buckets"].items())
        print(f"[{row['unit']}] {row['arm']:18s} {cells} " + " ".join(f"{k}={row[k]}" for k in ("requests_seen", "second_passes", "mean_tokens", "context_tokens") if row.get(k) is not None), flush=True)

    for unit in units[args.shard::args.shards]:
        name, block, metric, limit = unit["unit"], unit["context"], METRICS[unit["metric"]], unit["max_new_tokens"]
        cd_core.OVERRIDE["name"] = unit.get("template") or args.template      # e.g. plain text completion for this unit
        cd_core.JOIN["text"] = "\n\n"
        stop = unit.get("stop")

        def cut(ids: list[int]) -> list[int]:
            """A plain-completion model runs on into the next example; keep the tokens up to the stop pattern.
            With `keep_stop` the pattern itself is kept, so that what is recorded from the in-context model
            includes how it ends an answer; without it the adapted model never sees an ending and runs on
            (GSM8K on Mistral-7B, 4 December 2026: 220 generated tokens against 110)."""
            text = tok.decode(ids)
            found = re.search(stop, text) if stop else None
            if not found:
                return ids
            end = found.end() if unit.get("keep_stop") else found.start()
            k = len(ids)
            while k > 1 and len(tok.decode(ids[: k - 1])) >= end:
                k -= 1
            return ids[:k]

        def clean(text: str) -> str:                     # the answer, without the kept stop pattern
            return re.split(stop, text)[0] if stop else text

        def served(reqs: list[dict], block: str = block):
            prompts = [build_prompt(tok, block, r["prompt"]) for r in reqs]
            outs = [cut(o) for o in generate(model, tok, [q.ids for q in prompts], limit, args.batch_size, quiet=True)]
            return [build_prompt(tok, block, r["prompt"], o) for r, o in zip(reqs, outs)], [tok.decode(o) for o in outs]

        test = unit["test"]
        texts_log = []

        def keep(arm: str, n, texts: list[str]) -> None:           # raw generations, to audit the scoring
            texts_log.append({"unit": name, "arm": arm, "requests_seen": n, "texts": texts})
            (args.out / f"texts.{name.replace('/', '_')}.s{args.shard}.json").write_text(json.dumps(texts_log))
        if args.test_limit:
            test = [r for b in ("in_context", "other") for r in [x for x in test if x["bucket"] == b][: args.test_limit]]
        test_prompts, test_texts = served(test)
        flag = {"on": False}

        def score(texts: list[str], kl: dict | None = None) -> dict:
            agg = defaultdict(lambda: defaultdict(list))
            for r, text, t_text in zip(test, texts, test_texts):
                text, t_text = clean(text), clean(t_text)
                agg[r["bucket"]]["gold"].append(metric(text, r["answers"]))
                agg[r["bucket"]]["teacher"].append(metric(text, [t_text]) if unit["metric"] != "number" else float(
                    metric(text, r["answers"]) == metric(t_text, r["answers"])))
            out = {b: {k: sum(v) / len(v) for k, v in d.items()} | {"n": len(d["gold"])} for b, d in agg.items()}
            for b, v in (kl or {}).items():
                out[b]["kl"] = sum(v) / len(v)
            return out

        @torch.no_grad()
        def evaluate() -> dict:
            flag["on"] = True
            bare = [q.without_instruction()[: q.resp - (q.end - q.start)] for q in test_prompts]
            outs = [cut(o) for o in generate(model, tok, bare, limit, args.batch_size, quiet=True)]
            kl = defaultdict(list)
            for q, r in list(zip(test_prompts, test))[:: args.kl_stride]:
                if len(q.ids) - q.resp < 2:
                    continue
                ids = torch.tensor([q.without_instruction()], device=device)
                student = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False).logits[0, q.start:]
                flag["on"] = False
                full = torch.tensor([q.ids], device=device)
                teacher = model(input_ids=full, attention_mask=torch.ones_like(full), use_cache=False).logits[0, q.end:]
                flag["on"] = True
                kl[r["bucket"]].append(compare(teacher.float(), student.float(), q.resp - 1 - q.end)["kl"])
            flag["on"] = False
            texts = [tok.decode(o) for o in outs]
            keep(evaluate.arm, evaluate.n, texts)
            return {"buckets": score(texts, kl), "mean_tokens": round(sum(len(o) for o in outs) / len(outs), 1)}

        if args.check_recording:
            for q in test_prompts[: args.check_recording]:
                _, slow = O.serving_pass(model, q)
                _, fast = serving_pass_fast(model, q)
                worst = max(((f["z_rest"].float() - g["z_rest"].float()).norm() / g["z_rest"].float().norm()).item() for f, g in zip(fast, slow))
                worst_d = max(((f["d"].float() - g["d"].float()).norm() / g["d"].float().norm().clamp_min(1e-9)).item() for f, g in zip(fast, slow))
                print(f"[{name}] recording paths differ by at most {worst:.2e} (feature) and {worst_d:.2e} (target), relative", flush=True)
            continue
        emit({"unit": name, "arm": "with-context", "buckets": score(test_texts), "context_tokens": len(tok(block)["input_ids"]),
              "mean_tokens": round(sum(len(q.ids) - q.resp for q in test_prompts) / len(test_prompts), 1)})
        keep("with-context", None, test_texts)
        evaluate.arm, evaluate.n = "no-context", 0
        emit({"unit": name, "arm": "no-context", "requests_seen": 0, **evaluate()})
        if args.show:
            bare = [q.without_instruction()[: q.resp - (q.end - q.start)] for q in test_prompts[: args.show]]
            for r, a, b in zip(test, test_texts, generate(model, tok, bare, limit, args.batch_size, quiet=True)):
                print(f"--- gold {r['answers']}\n  WITH: {a[-220:]!r}\n  WITHOUT: {tok.decode(b)[-220:]!r}", flush=True)
        if args.baselines_only:
            continue

        stream_prompts, _ = served(unit["stream"])
        stream_prompts = [q for q in stream_prompts if len(q.ids) - q.resp >= 2][: args.stream_limit]
        configs = [(c.split(":")[0], float(c.split(":")[1]), float(c.split(":")[2])) for c in args.configs]
        sets = {}
        for cname, rho, lam in configs:
            parts = cname.split("+")
            sets[cname] = {"stats": [O.Stats(pr.in_features, pr.out_features, args.stats_device or device) for pr in projs],
                           "rho": rho, "lam": lam, "passes": 0, "patches": [None] * len(projs), "rng": random.Random(f"{name}-{cname}"),
                           "own": next((int(x[3:]) / 100 for x in parts if x.startswith("own")), 0.0),
                           "resp": next((float(x[4:] or 1) for x in parts if x.startswith("resp")), 0.0)}

        prox = []
        for spec in args.prox:
            pname, c, eta = spec.split(":")
            parts = pname.split("+")
            q_out = next((int(x[1:]) for x in parts if x[0] == "q" and x[1:].isdigit()), 0)
            prox.append({"name": pname, "c": float(c), "eta": float(eta), "passes": 0, "steps": 0, "q": q_out, "nob": "nob" in parts,
                         "avg": "avg" in parts, "resp": next((float(x[4:] or 1) for x in parts if x.startswith("resp")), 0.0),
                         "own": next((int(x[3:]) / 100 for x in parts if x.startswith("own")), 0.0), "rng": random.Random(f"{name}-{pname}"),
                         "warm": next((int(x[1:]) for x in parts if x[0] == "w" and x[1:].isdigit()), 5),
                         "Q": [None] * len(projs), "buf": [[] for _ in projs], "seconds": 0.0, "pend": [[] for _ in projs],
                         "pre": next((x[3:] for x in parts if x.startswith("pre")), None),
                         "layers": next((int(x[1:]) for x in parts if x[0] == "l" and x[1:].isdigit()), len(projs)),
                         "blk": next((int(x[3:]) for x in parts if x.startswith("blk")), 0),
                         "fw": next((float(x[2:]) for x in parts if x.startswith("fw") and x[2:3].isdigit()), None),
                         "W": [torch.zeros(pr.in_features + 1, q_out or pr.out_features, device=device) for pr in projs]})
        ref = {"var": 0.0, "n": 0}                                   # running mean feature variance of the last layer

        def prox_patches(P: dict) -> list:
            s0 = ref["var"] ** 0.5
            Ws = P["Wavg"] if P["avg"] and P.get("Wavg") is not None else P["W"]
            out = []
            for i, (W, Q) in enumerate(zip(Ws, P["Q"])):
                if (P["q"] and Q is None) or i >= P["layers"]:
                    out.append(None)
                    continue
                M, b = (W[:-1] @ Q.T, s0 * W[-1] @ Q.T) if P["q"] else (W[:-1], s0 * W[-1])
                out.append((M.to(dtype), (b * 0 if P["nob"] else b).to(dtype)))
            return out

        def prox_step(P: dict, i: int, Z: torch.Tensor, T: torch.Tensor, w) -> None:
            """One closed-form step on one request's rows: the smallest change of the adapter (in the ridge metric)
            that moves its output on these rows a fraction eta of the way to the targets. The solve is rows x rows."""
            W = P["W"][i]
            Za = torch.cat([Z.float(), torch.full((Z.shape[0], 1), 0.0 if P["nob"] else ref["var"] ** 0.5, device=Z.device)], 1)
            R = T.float() - Za @ W
            if w is not None:
                Za, R = Za * w.sqrt()[:, None], R * w.sqrt()[:, None]
            if P["pre"]:                                             # step in the metric of the fixed matrix M = (G0 + ridge)^-1
                Zp = Za[:, :-1] @ fixed_metric[P["pre"]][i]
                K = (Zp @ Za[:, :-1].T).double()
                K = (K + K.T) / 2 + P["c"] * K.diagonal().mean() * torch.eye(K.shape[0], dtype=K.dtype, device=K.device)
                W[:-1] += P["eta"] * (Zp.T @ torch.linalg.solve(K, R.double()).float())
                return
            K = (Za @ Za.T).double()
            K += P["c"] * Z.shape[1] * ref["var"] * torch.eye(K.shape[0], dtype=K.dtype, device=K.device)
            W += P["eta"] * (Za.T @ torch.linalg.solve(K, R.double()).float())

        def prox_update(P: dict, i: int, Z: torch.Tensor, T: torch.Tensor, w) -> None:
            if P["q"]:
                if P["Q"][i] is None:                                # warm-up: keep the rows, fix the output directions, then replay
                    P["buf"][i].append((Z, T.float(), w))
                    if len(P["buf"][i]) >= P["warm"] and sum(len(t) for _, t, _ in P["buf"][i]) >= P["q"]:
                        P["Q"][i] = torch.linalg.svd(torch.cat([t for _, t, _ in P["buf"][i]]), full_matrices=False)[2][: P["q"]].T.contiguous()
                        for Zb, Tb, wb in P["buf"][i]:
                            prox_block(P, i, Zb, Tb @ P["Q"][i], wb)
                        P["buf"][i] = None
                    return
                T = T.float() @ P["Q"][i]
            prox_block(P, i, Z, T, w)

        def prox_block(P: dict, i: int, Z: torch.Tensor, T: torch.Tensor, w) -> None:
            if not P["blk"]:
                return prox_step(P, i, Z, T, w)
            P["pend"][i].append((Z, T, torch.ones(Z.shape[0], device=Z.device) if w is None else w))
            if sum(len(z) for z, _, _ in P["pend"][i]) >= P["blk"]:
                Zc, Tc, wc = (torch.cat(x) for x in zip(*P["pend"][i]))
                k = 0
                while k + P["blk"] <= Zc.shape[0]:
                    prox_step(P, i, Zc[k: k + P["blk"]], Tc[k: k + P["blk"]], wc[k: k + P["blk"]])
                    k += P["blk"]
                P["pend"][i] = [(Zc[k:], Tc[k:], wc[k:])] if k < Zc.shape[0] else []

        def solve(cname: str) -> list:
            S = sets[cname]
            scale = S["stats"][-1].variance()
            return [tuple(t.to(dtype) for t in st.solve(S["rho"], S["lam"], scale=scale)) for st in S["stats"]]

        def weights(S: dict, n_req: int, n_resp: int):
            if not S["resp"] or not n_resp:
                return None
            w = torch.ones(n_req + n_resp, device=device)
            w[n_req:] = S["resp"] * n_req / n_resp
            return w

        fixed_metric = {}
        for mode in sorted({P["pre"] for P in prox if P["pre"]}):
            G0 = [torch.zeros(pr.in_features, pr.in_features, device=device) for pr in projs]
            rows0 = 0
            source = stream_prompts
            if mode == "other":                                      # another context's served stream (the next unit of the data file)
                every = [json.loads(line) for line in (HERE / "data" / args.data).read_text().splitlines()]
                o = every[([u["unit"] for u in every].index(name) + 1) % len(every)]
                assert o["unit"] != name, "preother needs a data file with more than one unit"
                source = [q for q in served(o["stream"], o["context"])[0] if len(q.ids) - q.resp >= 2]
            for q in source:
                if mode in ("own", "other"):
                    zs = [f["z_rest"] for f in (serving_pass_fast(model, q) if args.fast_recording else O.serving_pass(model, q))[1]]
                else:
                    zs = [z for z, _ in O.own_pass(model, q, [None] * len(projs))]
                for G, z in zip(G0, zs):
                    G += z.float().T @ z.float()
                rows0 += zs[0].shape[0]
                del zs
            scale0 = (G0[-1].diagonal() / rows0).mean().item()       # mean second moment of the last layer's features
            fixed_metric[mode] = [torch.linalg.inv((G.double() / rows0) + 0.03 * scale0 * torch.eye(G.shape[0], dtype=torch.double, device=device)).float()
                            for G in G0]
            del G0
            print(f"[{name}] fixed metric '{mode}' from {rows0} rows", flush=True)
        def clock() -> float:
            torch.cuda.synchronize() if device == "cuda" else None
            return time.time()

        def offline_ap(log: list) -> tuple[list, dict]:
            """Attention-Patching on a log: one pass with the context (kept: the output of every output projection),
            then per layer one pass over the log without the context and with the earlier patches on."""
            t_start = clock()
            targets, var = [], 0.0
            for q in log:
                feats = (serving_pass_fast(model, q) if args.fast_recording else O.serving_pass(model, q))[1]
                targets.append([f["a_out"].to("cpu", torch.float16) for f in feats])
                var += feats[-1]["z_rest"].float().var(0).mean().item()
                del feats
            scale = var / len(log)
            t_teacher = clock() - t_start
            patches = [None] * len(projs)
            for l, pr in enumerate(projs):
                st = O.Stats(pr.in_features, pr.out_features, device)
                for q, tg in zip(log, targets):
                    z_own, out_own = O.own_pass(model, q, patches)[l]
                    st.add(z_own, tg[l].to(device, z_own.dtype) - out_own, weights({"resp": 1.0}, q.resp - q.end, len(q.ids) - q.resp))
                patches[l] = tuple(t.to(dtype) for t in st.solve(0.03, 100.0, scale=scale))
                del st
            total = clock() - t_start
            return patches, {"gpu_seconds": round(total, 1), "teacher_seconds": round(t_teacher, 1), "forward_passes": len(log) * (len(projs) + 1),
                             "gpu_seconds_early_exit": round(t_teacher + (total - t_teacher) * (len(projs) + 1) / (2 * len(projs)), 1)}

        def offline_lora(log: list, lr: float) -> tuple[list, dict]:
            """A LoRA on the first output projections, trained without the context to the in-context model's token
            distributions on the logged requests (request and answer positions). Adam, one request per step, the epoch
            with the lowest loss on a held-out tenth is kept."""
            t_start = clock()
            K, r = args.offline_layers, args.offline_rank
            gen = torch.Generator(device="cpu").manual_seed(0)
            As = [(torch.randn(pr.in_features, r, generator=gen) / pr.in_features ** 0.5).to(device).requires_grad_(True) for pr in projs[:K]]
            Bs = [torch.zeros(r, pr.out_features, device=device, requires_grad=True) for pr in projs[:K]]
            teacher = []
            with torch.no_grad():
                for q in log:
                    full = torch.tensor([q.ids], device=device)
                    logits = model(input_ids=full, attention_mask=torch.ones_like(full), use_cache=False).logits[0, q.end:]
                    teacher.append(torch.log_softmax(logits.float(), -1).to("cpu", torch.float16))
            t_teacher = clock() - t_start
            held = set(range(0, len(log), 10))
            train = [i for i in range(len(log)) if i not in held]
            opt = torch.optim.Adam(As + Bs, lr=lr)
            handles = [pr.register_forward_hook(lambda mod, a, out, A_=A_, B_=B_: out + (a[0].to(A_.dtype) @ A_ @ B_).to(out.dtype))
                       for pr, A_, B_ in zip(projs, As, Bs)]

            def loss_on(i: int) -> torch.Tensor:
                q = log[i]
                ids = torch.tensor([q.without_instruction()], device=device)
                student = torch.log_softmax(model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False).logits[0, q.start:].float(), -1)
                t = teacher[i].to(device, torch.float32)
                return (t.exp() * (t - student)).sum(-1).mean()
            best, best_state, curve, rng, steps = float("inf"), None, [], random.Random(0), 0
            try:
                for epoch in range(args.offline_epochs):
                    rng.shuffle(train)
                    for i in train:
                        with torch.enable_grad():
                            loss = loss_on(i)
                            opt.zero_grad(set_to_none=True)
                            loss.backward()
                        opt.step()
                        steps += 1
                    with torch.no_grad():
                        val = sum(loss_on(i).item() for i in held) / len(held)
                    curve.append(round(val, 4))
                    if val < best - 1e-4:
                        best, best_state, since = val, ([a.detach().clone() for a in As], [b.detach().clone() for b in Bs]), 0
                    else:
                        since += 1
                        if since >= 2:
                            break
            finally:
                for h in handles:
                    h.remove()
            total = clock() - t_start
            patches = [((a @ b).to(dtype), torch.zeros(b.shape[1], device=device, dtype=dtype)) for a, b in zip(*best_state)]
            teacher.clear()
            del As, Bs, opt
            return patches, {"gpu_seconds": round(total, 1), "teacher_seconds": round(t_teacher, 1), "steps": steps, "epochs": len(curve),
                             "held_out_kl": curve, "lr": lr, "layers": K, "rank": r}

        def offline(n: int) -> None:
            log = stream_prompts[:n]
            runs = [("ap", None)] if "ap" in args.offline else []
            runs += [("lora", lr) for lr in args.offline_lr] if "lora" in args.offline else []
            for kind, lr in runs:
                patches, info = offline_ap(log) if kind == "ap" else offline_lora(log, lr)
                arm = f"offline/{kind}" + (f"/lr{lr:g}" if lr else "")
                evaluate.arm, evaluate.n = arm, n
                with patched(model, patches, flag):
                    emit({"unit": name, "arm": arm, "requests_seen": n, **info, **evaluate()})
                print(f"[{name}] {arm} n={n} {json.dumps(info)}", flush=True)
                del patches
                torch.cuda.empty_cache()

        t0, last = time.time(), len(stream_prompts)
        marks = {c for c in args.checkpoints if c < last} | {last}
        for n, q in enumerate(stream_prompts, 1):
            _, feats = serving_pass_fast(model, q) if args.fast_recording else O.serving_pass(model, q)
            n_req, n_resp = q.resp - q.end, len(q.ids) - q.resp
            for cname, S in sets.items():
                w = weights(S, n_req, n_resp)
                for st, f in zip(S["stats"], feats):
                    st.add(f["z_rest"], f["d"], w)
                if S["own"] and S["rng"].random() < S["own"]:
                    live = [None if pt is None else (pt[0].to(device), pt[1].to(device)) for pt in S["patches"]]
                    # The context-free forward also gives a label-free reading of how far the current adapter is from
                    # the served behaviour: the share of answer tokens it would have predicted (top-1) without the
                    # context. Logged per probe; a deployment would use it to decide when the context can be dropped.
                    cap = {}
                    hook = model.model.register_forward_hook(lambda mod, a, out: cap.__setitem__("h", out.last_hidden_state))
                    try:
                        pairs = O.own_pass(model, q, live)
                    finally:
                        hook.remove()
                    bare_ids = q.without_instruction()
                    r0 = q.resp - (q.end - q.start)
                    if len(bare_ids) > r0:
                        pred = model.lm_head(cap["h"][0, r0 - 1: -1]).argmax(-1)
                        gold_ids = torch.tensor(bare_ids[r0:], device=device)
                        S.setdefault("probes", []).append({"n": n, "agree": (pred == gold_ids).float().mean().item(),
                                                           "adapter": S["patches"][0] is not None, "tokens": len(bare_ids) - r0})
                        (args.out / f"probes.{name.replace('/', '_')}.{cname.replace('+', '_')}.s{args.shard}.json").write_text(json.dumps(S["probes"]))
                    del live
                    for st, f, (z_own, out_own) in zip(S["stats"], feats, pairs):
                        st.add(z_own, f["a_out"] - out_own, w)
                    S["passes"] += 1
                if S["own"] and n % args.refresh == 0:
                    S["patches"] = solve(cname)
            if prox:
                ref["n"] += 1
                ref["var"] += (feats[-1]["z_rest"].float().var(0).mean().item() - ref["var"]) / ref["n"]
                for P in prox:
                    tp = time.time()
                    w = weights(P, n_req, n_resp)
                    if P["fw"] is not None:
                        w = torch.ones(n_req + n_resp, device=device)
                        w[n_req:] = P["fw"]
                    for i, f in enumerate(feats[: P["layers"]]):
                        prox_update(P, i, f["z_rest"], f["d"], w)
                    P["steps"] += 1
                    if P["avg"] and P["steps"] > 10:
                        if P.get("Wavg") is None:
                            P["Wavg"] = [W.clone() for W in P["W"]]
                        else:
                            for Wa, W in zip(P["Wavg"], P["W"]):
                                Wa += (W - Wa) / (P["steps"] - 10)
                    torch.cuda.synchronize() if device == "cuda" else None
                    P["seconds"] += time.time() - tp
                    live = prox_patches(P)
                    if P["own"] and all(pt is not None for pt in live[: P["layers"]]) and P["rng"].random() < P["own"]:
                        for i, (f, (z_own, out_own)) in enumerate(zip(feats[: P["layers"]], O.own_pass(model, q, live))):
                            prox_update(P, i, z_own, f["a_out"] - out_own, w)
                        P["passes"] += 1
                    del live
            del feats
            if n in marks and args.offline:
                offline(n)
            if n in marks:
                for P in prox:
                    live = prox_patches(P)[: P["layers"]]                # the adapted layers are the first ones
                    if any(pt is None for pt in live):
                        continue
                    evaluate.arm, evaluate.n = f"prox/{P['name']}", n
                    with patched(model, live, flag):
                        emit({"unit": name, "arm": f"prox/{P['name']}", "requests_seen": n, "rho": P["c"], "lr": P["eta"],
                              "second_passes": P["passes"] or None, "update_seconds": round(P["seconds"], 2),
                              "state_mib": round(sum(W.numel() for W in P["W"]) * 4 / 2 ** 20), **evaluate()})
                    del live
                for cname, S in sets.items():
                    live = [(W.to(device), b.to(device)) for W, b in solve(cname)]
                    evaluate.arm, evaluate.n = f"online/{cname}", n
                    with patched(model, live, flag):
                        emit({"unit": name, "arm": f"online/{cname}", "requests_seen": n, "rho": S["rho"], "lam": S["lam"],
                              "second_passes": S["passes"] or None, "seconds": round(time.time() - t0), **evaluate()})
                    if n == last and cname == configs[0][0]:
                        L = len(live)
                        for spec in args.layer_subsets:
                            kind, k, rank = re.match(r"(first|last|mid)(\d+)(?:r(\d+))?$", spec).groups()   # e.g. first20r256
                            k = int(k)
                            chosen = set(range(k) if spec.startswith("first") else range(L - k, L) if spec.startswith("last")
                                         else range((L - k) // 2, (L - k) // 2 + k))
                            def low(W):                          # the fitted matrix truncated to `rank` by SVD (nothing refitted)
                                if not rank:
                                    return W
                                U, sv, Vh = torch.linalg.svd(W.double(), full_matrices=False)
                                r = int(rank)
                                return ((U[:, :r] * sv[:r]) @ Vh[:r]).to(W.dtype)
                            handles = [pr.register_forward_hook(lambda mod, a, out, W=low(W), b=b: out + (a[0] @ W + b) if flag["on"] else None)
                                       for i, (pr, (W, b)) in enumerate(zip(projs, live)) if i in chosen]
                            evaluate.arm, evaluate.n = f"online/{cname}@{spec}", n
                            try:
                                emit({"unit": name, "arm": f"online/{cname}@{spec}", "requests_seen": n, **evaluate()})
                            finally:
                                for h in handles:
                                    h.remove()
                        if args.export:
                            kind, k, rank = re.match(r"(first)(\d+)r(\d+)$", args.export).groups()
                            k, rank = int(k), int(rank)
                            scale = S["stats"][-1].variance()
                            factors, full = [], []
                            for st in S["stats"]:
                                G = st.G.double() / st.n
                                W = torch.linalg.solve(G + (S["rho"] + S["lam"] / st.n) * scale * torch.eye(G.shape[0], dtype=G.dtype, device=G.device),
                                                       st.C.double() / st.n)
                                full.append(W.to(dtype).cpu())
                                if len(factors) < k:
                                    U, sv, Vh = torch.linalg.svd(W, full_matrices=False)
                                    root = sv[:rank].sqrt()
                                    factors.append(((U[:, :rank] * root).float().cpu(), (root[:, None] * Vh[:rank]).float().cpu()))   # W = P @ Q
                                del G, W
                            for arm, mats in ((f"online/{cname}@all/nobias", full), (f"online/{cname}@{args.export}/nobias", [P @ Q for P, Q in factors])):
                                handles = [pr.register_forward_hook(lambda mod, a, out, W=W.to(device, dtype): out + a[0] @ W if flag["on"] else None)
                                           for pr, W in zip(projs, mats)]
                                evaluate.arm, evaluate.n = arm, n
                                try:
                                    emit({"unit": name, "arm": arm, "requests_seen": n, **evaluate()})
                                finally:
                                    for h in handles:
                                        h.remove()
                            from safetensors.torch import save_file
                            dest = args.out / "export" / name.replace("/", "_")
                            dest.mkdir(parents=True, exist_ok=True)
                            tensors = {}
                            for i, (P, Q) in enumerate(factors):          # the layer computes x @ W = x @ P @ Q, i.e. weight delta (P @ Q).T = B A
                                key = f"base_model.model.model.layers.{i}.self_attn.o_proj"
                                tensors[key + ".lora_A.weight"] = P.T.contiguous()
                                tensors[key + ".lora_B.weight"] = Q.T.contiguous()
                            save_file(tensors, str(dest / "adapter_model.safetensors"))
                            (dest / "adapter_config.json").write_text(json.dumps({
                                "peft_type": "LORA", "task_type": "CAUSAL_LM", "r": rank, "lora_alpha": rank, "target_modules": ["o_proj"],
                                "lora_dropout": 0.0, "bias": "none", "base_model_name_or_path": args.model, "inference_mode": True}))
                            (dest / "test.json").write_text(json.dumps({
                                "unit": name, "metric": unit["metric"], "stop": stop, "max_new_tokens": limit, "layers": k, "rank": rank,
                                "items": [{"with_ids": q.ids[: q.resp], "bare_ids": q.without_instruction()[: q.resp - (q.end - q.start)],
                                           "answers": r["answers"], "bucket": r["bucket"]} for q, r in zip(test_prompts, test)]}))
                            del full, factors
                    del live
        sets.clear()
        del prox
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
