"""A timed, end-to-end run of online context distillation on one stream, batch size 1.

Phase 0 (reference): every request of the stream is served with the context held as a cached
prefix (key/value cache built once), greedy decoding, nothing recorded. Wall time per request
is what a deployment that keeps the prompt pays.

Phase 1 (ours): the same requests in the same order.
  * While learning, a request is served exactly as in phase 0, with two hooks per layer that
    keep the attention step's input and the output projection's output for the tokens being
    processed (the request in one step, then each generated token as it is decoded).
  * After the answer is complete, one attention step per layer over the tokens that are not
    context gives the context-hidden feature; the difference of the two outputs is the context's
    contribution. Both go into the running sums. No block is re-run with changed inputs and no
    attention weights are read, so this is the fused attention path throughout.
  * Every `--refresh` requests the per-layer ridge systems are solved.
  * With `--probe P`, P per cent of requests also get a context-free forward with the current
    adapter (teacher-forced on the served answer). It adds to the sums as in the "extra" arm and
    yields the label-free agreement used to decide when to stop sending the context.
  * Once the mean agreement of the last `--window` probes reaches `--threshold` (and at least
    `--min-requests` were seen), or at `--switch-at` requests if given, the adapter is merged into
    the output projections and every later request is served WITHOUT the context.
Every step is timed with the GPU synchronised. The output has one row per request and phase, so
cumulative cost and the quality after the switch (against gold answers and against the phase-0
answers to the same requests) can be read off.

python demo_switch.py --model <path> --data bench_gsm8k_raw_long.jsonl --out results/<run> --probe 10
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, DynamicCache

import cd_core
import run_ap_cd as A
import run_online_cd as O
from cd_core import build_prompt
from metrics import METRICS

HERE = Path(__file__).parent


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--model", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--unit", type=int, default=0)
    p.add_argument("--dtype", default="float32")
    p.add_argument("--requests", type=int, default=None, help="use only the first N stream requests")
    p.add_argument("--rho", type=float, default=0.0003)
    p.add_argument("--lam", type=float, default=30.0)
    p.add_argument("--resp", type=float, default=1.0, help="weight of the answer positions together, relative to the request positions together")
    p.add_argument("--probe", type=int, default=10, help="per cent of requests that also get a context-free forward (0: strict)")
    p.add_argument("--refresh", type=int, default=25)
    p.add_argument("--signal-only", action="store_true", help="the context-free forwards are used for the switch signal only and "
                   "add nothing to the fit (strictly single-pass learning)")
    p.add_argument("--threshold", type=float, default=0.9)
    p.add_argument("--window", type=int, default=10)
    p.add_argument("--min-requests", type=int, default=50)
    p.add_argument("--switch-at", type=int, default=None, help="switch after this many requests instead of using the probe rule")
    p.add_argument("--sum-dtype", default="float32", choices=["float64", "float32"])
    p.add_argument("--stats-device", default=None)
    p.add_argument("--attn", default="sdpa")
    p.add_argument("--update", default="sums", choices=["sums", "step"], help="sums: running sums and a ridge solve every --refresh requests; "
                   "step: no sums, one closed-form step on the adapter per request (state: d_in x --rank per layer)")
    p.add_argument("--rank", type=int, default=128, help="step: number of output directions, taken from the targets of the first --warm requests")
    p.add_argument("--warm", type=int, default=5)
    p.add_argument("--step-c", type=float, default=10.0, help="step: damping, in units of d_in times the mean feature variance")
    p.add_argument("--layers", type=int, default=None, help="adapt only the first N layers")
    p.add_argument("--check", type=int, default=0, help="on the first N requests, compare what was recorded while decoding with "
                   "run_online_bench.serving_pass_fast on the finished prompt (one uncached forward)")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    O.Stats.dtype = getattr(torch, args.sum_dtype)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = cd_core.load_tokenizer(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=getattr(torch, args.dtype), attn_implementation=args.attn).to(device).eval()
    for param in model.parameters():
        param.requires_grad_(False)
    dtype = next(model.parameters()).dtype
    layers, projs = O.decoder_layers(model), A.projections(model)
    n_all = len(layers)
    if args.layers:
        layers, projs = layers[: args.layers], projs[: args.layers]
    unit = [json.loads(line) for line in (HERE / "data" / args.data).read_text().splitlines()][args.unit]
    cd_core.OVERRIDE["name"] = unit.get("template")
    cd_core.JOIN["text"] = "\n\n"
    block, metric, limit, stop = unit["context"], METRICS[unit["metric"]], unit["max_new_tokens"], unit.get("stop")
    stream = unit["stream"][: args.requests]
    clean = (lambda t: re.split(stop, t)[0]) if stop else (lambda t: t)
    log = (args.out / "demo.jsonl").open("w")

    def emit(row: dict) -> None:
        log.write(json.dumps(row) + "\n")
        log.flush()

    def sync() -> float:
        if device == "cuda":
            torch.cuda.synchronize()
        return time.perf_counter()

    prompts = [build_prompt(tok, block, r["prompt"]) for r in stream]
    s, e = prompts[0].start, prompts[0].end
    prefix = prompts[0].ids[:e]
    assert all(q.ids[:e] == prefix and q.end == e for q in prompts), "the context must tokenise to one shared prefix"
    print(f"unit {unit['unit']}: context {e - s} tokens, {len(stream)} requests, {len(layers)} layers", flush=True)

    # ---- hooks that keep, per layer, what the attention step saw for the tokens being processed
    grab = {"on": False, "kw": [None] * len(layers), "h": [[] for _ in layers], "pos": [[] for _ in layers], "out": [[] for _ in layers]}

    def pre(i):
        def hook(mod, a, kw):
            if not grab["on"]:
                return
            h = a[0] if a else kw["hidden_states"]
            grab["h"][i].append(h)
            if kw.get("position_embeddings") is not None:
                grab["pos"][i].append(kw["position_embeddings"])
            if grab["kw"][i] is None:
                grab["kw"][i] = {k: v for k, v in kw.items() if k not in ("hidden_states", "position_embeddings", "attention_mask",
                                                                           "past_key_value", "past_key_values", "cache_position")}
        return hook

    def post(i):
        def hook(mod, a, out):
            if grab["on"]:
                grab["out"][i].append(out[0])
        return hook

    for i, layer in enumerate(layers):
        layer.self_attn.register_forward_pre_hook(pre(i), with_kwargs=True)
        layer.self_attn.o_proj.register_forward_hook(post(i))

    def reset() -> None:
        for key in ("h", "pos", "out"):
            grab[key] = [[] for _ in layers]

    # ---- the context as a cached prefix, built once; its first `s` tokens are not context and are kept for the recording step
    @torch.no_grad()
    def build_cache():
        grab["on"] = True
        reset()
        ids = torch.tensor([prefix], device=device)
        t0 = sync()
        past = model.model(input_ids=ids, past_key_values=DynamicCache(), use_cache=True).past_key_values
        seconds = sync() - t0
        head = [(grab["h"][i][0][:, :s].clone(), tuple(x[:, :s].clone() for x in grab["pos"][i][0]) if grab["pos"][i] else None)
                for i in range(len(layers))]
        grab["on"] = False
        reset()
        return past, head, seconds

    @torch.no_grad()
    def serve(ids: list[int], past, n_past: int, record: bool):
        """Greedy decoding after `ids`, on top of a cache of n_past tokens (or none). Returns the generated
        tokens (the stop pattern kept) and the seconds taken. The last generated token is also fed, so that
        every answer token has been through the model once (needed by the recording; counted in every arm)."""
        grab["on"] = record
        cache = past if past is not None else DynamicCache()
        x = torch.tensor([ids], device=device)
        mask = torch.ones(1, n_past + len(ids), dtype=torch.long, device=device)
        out_ids: list[int] = []
        t0 = sync()
        out = model.model(input_ids=x, past_key_values=cache, use_cache=True, attention_mask=mask)
        while True:
            nxt = model.lm_head(out.last_hidden_state[:, -1]).argmax(-1, keepdim=True)
            out_ids.append(nxt.item())
            mask = torch.cat([mask, mask[:, :1]], 1)
            out = model.model(input_ids=nxt, past_key_values=out.past_key_values, use_cache=True, attention_mask=mask)
            if len(out_ids) >= limit or out_ids[-1] == tok.eos_token_id or (stop and re.search(stop, tok.decode(out_ids))):
                break
        seconds = sync() - t0
        grab["on"] = False
        if past is not None:
            past.crop(n_past)                      # back to the bare context for the next request
        return out_ids, seconds

    @torch.no_grad()
    def record(head) -> list[dict]:
        """Per layer: one attention step over the tokens that are not context (the short head, the request
        and the answer), from the inputs kept while serving. Returns feature, target and recorded output at
        the request and answer positions."""
        feats = []
        n = s + sum(h.shape[1] for h in grab["h"][0])
        mask = torch.full((n, n), torch.finfo(dtype).min, dtype=dtype, device=device).triu(1)[None, None]
        for i, layer in enumerate(layers):
            h = torch.cat([head[i][0]] + grab["h"][i], 1)
            kw = dict(grab["kw"][i])
            if head[i][1] is not None:
                kw["position_embeddings"] = tuple(torch.cat([head[i][1][k]] + [pos[k] for pos in grab["pos"][i]], 1) for k in range(len(head[i][1])))
            full = torch.cat(grab["out"][i], 0)
            seen = {}
            hook = layer.self_attn.o_proj.register_forward_hook(lambda mod, x, out: seen.update(z=x[0][0, s:], o=out[0, s:]))
            try:
                layer.self_attn(hidden_states=h, attention_mask=mask, **kw)
            finally:
                hook.remove()
            feats.append({"z_rest": seen["z"], "d": full - seen["o"], "a_out": full})
        return feats

    # ---- phase 0: keep the prompt
    past, head, t_build = build_cache()
    emit({"phase": "build_cache", "seconds": t_build, "context_tokens": e - s})
    serve(prompts[0].ids[e:], past, e, False)                                   # warm-up, not counted
    reference = []
    for n, (q, r) in enumerate(zip(prompts, stream), 1):
        out_ids, seconds = serve(q.ids[e:], past, e, False)
        text = tok.decode(out_ids)
        reference.append((out_ids, text))
        emit({"phase": "keep_prompt", "n": n, "bucket": r.get("bucket"), "serve": seconds, "request_tokens": len(q.ids) - e, "answer_tokens": len(out_ids),
              "gold": metric(clean(text), r["answers"])})
    print(f"phase 0 done: {sum(len(o) for o, _ in reference) / len(reference):.0f} answer tokens per request", flush=True)

    # ---- phase 1: learn while serving, then drop the prompt
    step = args.update == "step"
    pad = [None] * (n_all - len(projs))
    patches, probes, switched = [None] * len(projs), [], None
    if step:
        Wp = [torch.zeros(pr.in_features + 1, args.rank, device=device) for pr in projs]     # the whole learning state, with Q below
        Q, buf, rv = [None] * len(projs), [[] for _ in projs], {"var": 0.0, "n": 0}
        stats = None
        state_bytes = sum(W.numel() * 4 + pr.out_features * args.rank * 4 for W, pr in zip(Wp, projs))
    else:
        stats = [O.Stats(pr.in_features, pr.out_features, args.stats_device or device) for pr in projs]
        state_bytes = sum((st.G.numel() + st.C.numel() + st.sz.numel() + st.sy.numel()) * st.G.element_size() for st in stats)
    emit({"phase": "state", "update": args.update, "layers": len(projs), "bytes": state_bytes,
          "adapter_bytes": sum(pr.weight.numel() * pr.weight.element_size() for pr in projs)})
    print(f"learning state {state_bytes / 2**20:.0f} MiB over {len(projs)} layers", flush=True)

    def step_update(i: int, Z: torch.Tensor, T: torch.Tensor, w: torch.Tensor) -> None:
        """One closed-form step on this request's positions (see prox_update in run_online_cd.py)."""
        if Q[i] is None:
            buf[i].append(T.float())
            if len(buf[i]) >= args.warm and sum(len(t) for t in buf[i]) >= args.rank:
                Q[i] = torch.linalg.svd(torch.cat(buf[i]), full_matrices=False)[2][: args.rank].T.contiguous()
                buf[i] = None
            return
        Za = torch.cat([Z.float(), torch.full((Z.shape[0], 1), rv["var"] ** 0.5, device=Z.device)], 1)
        R = T.float() @ Q[i] - Za @ Wp[i]
        Za, R = Za * w.sqrt()[:, None], R * w.sqrt()[:, None]
        K = (Za @ Za.T).double()
        K += args.step_c * Z.shape[1] * rv["var"] * torch.eye(K.shape[0], dtype=K.dtype, device=K.device)
        Wp[i] += Za.T @ torch.linalg.solve(K, R.double()).float()

    def solve() -> list:
        if step:
            s0 = rv["var"] ** 0.5
            return [None if q is None else ((W[:-1] @ q.T).to(dtype), (s0 * W[-1] @ q.T).to(dtype)) for W, q in zip(Wp, Q)]
        scale = stats[-1].variance()
        return [tuple(t.to(device, dtype) for t in st.solve(args.rho, args.lam, scale=scale)) for st in stats]

    for n, (q, r) in enumerate(zip(prompts, stream), 1):
        row = {"phase": "ours", "n": n, "bucket": r.get("bucket")}
        if switched is None:
            reset()
            out_ids, row["serve"] = serve(q.ids[e:], past, e, True)
            t0 = sync()
            feats = record(head)
            if n <= args.check:
                from run_online_bench import serving_pass_fast
                _, ref = serving_pass_fast(model, build_prompt(tok, block, r["prompt"], out_ids))
                rel = lambda k: max(((f[k].float() - g[k].float()).norm() / g[k].float().norm().clamp_min(1e-9)).item() for f, g in zip(feats, ref))
                print(f"request {n}: recorded while decoding against one uncached pass, largest relative difference over layers: "
                      f"feature {rel('z_rest'):.2e}, target {rel('d'):.2e}, output {rel('a_out'):.2e}", flush=True)
                del ref
            n_req, n_resp = len(q.ids) - e, len(out_ids)
            w = torch.ones(n_req + n_resp, device=device)
            if args.resp:
                w[n_req:] = args.resp * n_req / n_resp
            if step:
                rv["n"] += 1
                rv["var"] += (feats[-1]["z_rest"].float().var(0).mean().item() - rv["var"]) / rv["n"]
                for i, f in enumerate(feats):
                    step_update(i, f["z_rest"], f["d"], w)
            else:
                for st, f in zip(stats, feats):
                    st.add(f["z_rest"], f["d"], w)
            row["record"] = sync() - t0
            if args.probe and n % max(round(100 / args.probe), 1) == 0:
                t0 = sync()
                full_q = build_prompt(tok, block, r["prompt"], out_ids)
                if step:
                    patches = solve()
                cap = {}
                hook = model.model.register_forward_hook(lambda mod, a, out: cap.__setitem__("h", out.last_hidden_state))
                try:
                    pairs = O.own_pass(model, full_q, patches + pad)
                finally:
                    hook.remove()
                r0 = full_q.resp - (e - s)
                agree = (model.lm_head(cap["h"][0, r0 - 1: -1]).argmax(-1) == torch.tensor(out_ids, device=device)).float().mean().item()
                if not args.signal_only and step:
                    for i, (f, (z_own, out_own)) in enumerate(zip(feats, pairs)):
                        if Q[i] is not None:
                            step_update(i, z_own, f["a_out"] - out_own, w)
                elif not args.signal_only:
                    for st, f, (z_own, out_own) in zip(stats, feats, pairs):
                        st.add(z_own, f["a_out"] - out_own, w)
                row["probe"], row["agree"] = sync() - t0, agree
                probes.append({"n": n, "agree": agree, "adapter": patches[0] is not None})
                if step:
                    patches = [None] * len(projs)                # the full-size adapter exists only during a probe and at the merge
            del feats
            if not step and n % args.refresh == 0:
                t0 = sync()
                patches = solve()
                row["solve"] = sync() - t0
            recent = [x["agree"] for x in probes if x["adapter"]][-args.window:]
            ready = (n >= args.switch_at) if args.switch_at else (
                n >= args.min_requests and len(recent) == args.window and sum(recent) / len(recent) >= args.threshold)
            if ready and n < len(stream):
                t0 = sync()
                patches = solve()
                for pr, (W, b) in zip(projs, patches):          # merged: serving the adapted model costs what the plain model costs
                    pr.weight.data += W.T
                    pr.bias = torch.nn.Parameter(b.clone(), requires_grad=False)
                row["merge"] = sync() - t0
                switched = n
                row["peak_gib"] = torch.cuda.max_memory_allocated() / 2**30 if device == "cuda" else None
                del stats, past
                torch.cuda.empty_cache()
                print(f"switched after {n} requests (mean agreement of last probes {sum(recent) / max(len(recent), 1):.3f})", flush=True)
        else:
            out_ids, row["serve"] = serve(q.without_instruction(), None, 0, False)
            row["no_context"] = True
        text = tok.decode(out_ids)
        row.update(answer_tokens=len(out_ids), gold=metric(clean(text), r["answers"]),
                   same_as_reference=float(metric(clean(text), r["answers"]) == metric(clean(reference[n - 1][1]), r["answers"]))
                   if unit["metric"] == "number" else metric(clean(text), [clean(reference[n - 1][1])]))
        emit(row)
    emit({"phase": "summary", "switched_after": switched, "probes": probes})
    print("done; switched after", switched, flush=True)


if __name__ == "__main__":
    main()
