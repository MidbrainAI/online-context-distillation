"""Cost of online context distillation next to ordinary serving, measured in plain PyTorch.

What a deployment would run, and what is timed here (forward passes only, batch size 1):
  cached    serving with the context: the query tokens attend to the context's cached keys and
            values (prefix caching). This is the baseline the method has to beat or sit beside.
  uncached  the same without a prefix cache: context and query processed together.
  record    the extra work per served request: per layer, one attention call over the query
            tokens only (what gives the context-hidden features without attention weights),
            the output projection, and the update of the running sums (G += Z'Z, C += Z'D).
  bare      serving WITHOUT the context, no adapter.
  adapted   serving without the context with the adapter on the attention output projection,
            as a full matrix and as a low-rank pair.
  solve     the ridge solve for all layers (not on the serving path; run now and then).
It also prints the memory of the running sums and of the adapter per context.

This gives ratios of arithmetic and memory. It says nothing about an inference engine's
batching, kernel launch overhead or graph capture.

    python bench_serving.py --model <path> [--dtype bfloat16] [--context 512 2048] [--query 64]
"""
from __future__ import annotations

import argparse
import json
import time

import torch
from transformers import AutoModelForCausalLM

from cd_core import decoder_layers


def timed(fn, repeats: int) -> float:
    """Median seconds of fn() after one warm-up call."""
    fn()
    out = []
    for _ in range(repeats):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        out.append(time.perf_counter() - t0)
    return sorted(out)[len(out) // 2]


@torch.no_grad()
def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--model", required=True)
    p.add_argument("--dtype", default="float32")
    p.add_argument("--context", type=int, nargs="*", default=[512, 2048])
    p.add_argument("--query", type=int, nargs="*", default=[64, 256])
    p.add_argument("--ranks", type=int, nargs="*", default=[64, 256])
    p.add_argument("--sum-dtype", default="float64", choices=["float64", "float32"])
    p.add_argument("--repeats", type=int, default=7)
    p.add_argument("--decode-tokens", type=int, default=64, help="greedy decode steps timed after the query is processed (0 to skip)")
    p.add_argument("--out", default=None)
    args = p.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=getattr(torch, args.dtype)).to(device).eval()
    layers = decoder_layers(model)
    projs = [layer.self_attn.o_proj for layer in layers]
    d_in, d_out, L = projs[0].in_features, projs[0].out_features, len(layers)
    sdt = getattr(torch, args.sum_dtype)
    gen = torch.Generator().manual_seed(0)
    vocab = model.config.vocab_size
    rows = []
    for tq in args.query:
        q_ids = torch.randint(1000, vocab - 1000, (1, tq), generator=gen).to(device)

        def bare():
            model.model(input_ids=q_ids, use_cache=False)

        # Capture every attention call of a query-only pass; replaying them is the recording work.
        calls, handles = {}, []
        for i, layer in enumerate(layers):
            handles.append(layer.self_attn.register_forward_pre_hook(
                lambda mod, a, kw, i=i: calls.__setitem__(i, (a, kw)), with_kwargs=True))
        bare()
        for h in handles:
            h.remove()
        G = [torch.zeros(d_in, d_in, dtype=sdt, device=device) for _ in range(L)]
        C = [torch.zeros(d_in, d_out, dtype=sdt, device=device) for _ in range(L)]
        seen = {}
        grab = [pr.register_forward_hook(lambda m, a, out, i=i: seen.__setitem__(i, (a[0][0], out[0]))) for i, pr in enumerate(projs)]

        def attention_only():
            for i, layer in enumerate(layers):
                a, kw = calls[i]
                layer.self_attn(*a, **kw)

        def record():
            for i, layer in enumerate(layers):
                a, kw = calls[i]
                layer.self_attn(*a, **kw)
                z, o = seen[i]
                z, o = z.to(sdt), o.to(sdt)
                G[i].addmm_(z.T, z)
                C[i].addmm_(z.T, o)

        t_bare = timed(bare, args.repeats)
        t_attn = timed(attention_only, args.repeats)
        t_record = timed(record, args.repeats)
        for h in grab:
            h.remove()

        def solve():
            for i in range(L):
                torch.linalg.solve(G[i] + torch.eye(d_in, dtype=sdt, device=device), C[i])

        t_solve = timed(solve, 2)
        G.clear()
        C.clear()
        torch.cuda.empty_cache()

        def with_adapter(make):
            hs = [pr.register_forward_hook(make()) for pr in projs]
            try:
                return timed(bare, args.repeats)
            finally:
                for h in hs:
                    h.remove()

        dt = next(model.parameters()).dtype

        def dense():
            W = torch.zeros(d_in, d_out, dtype=dt, device=device)
            return lambda m, a, out: out + a[0] @ W

        t_dense = with_adapter(dense)
        t_low = {}
        for r in args.ranks:
            def low(r=r):
                A_, B_ = torch.zeros(d_in, r, dtype=dt, device=device), torch.zeros(r, d_out, dtype=dt, device=device)
                return lambda m, a, out: out + (a[0] @ A_) @ B_
            t_low[r] = with_adapter(low)

        for tc in args.context:
            c_ids = torch.randint(1000, vocab - 1000, (1, tc), generator=gen).to(device)
            from transformers import DynamicCache            # Gemma-2's default cache is fixed-size and cannot be extended
            past = model.model(input_ids=c_ids, past_key_values=DynamicCache(), use_cache=True).past_key_values

            def cached():
                import copy
                model.model(input_ids=q_ids, past_key_values=copy.deepcopy(past), use_cache=True,
                            attention_mask=torch.ones(1, tc + tq, dtype=torch.long, device=device))

            def copy_only():
                import copy
                copy.deepcopy(past)

            def uncached():
                model.model(input_ids=torch.cat([c_ids, q_ids], 1), use_cache=False)

            def decode_ms(prefix_cache, n_prefix: int, hooked: bool) -> float:
                """Milliseconds per generated token over a greedy decode loop that follows the query, with a
                cached context of n_prefix tokens (or none) and optionally the dense adapter. Median of three."""
                import copy
                hs = [pr.register_forward_hook(dense()) for pr in projs] if hooked else []
                times = []
                try:
                    for _ in range(4):
                        cache = copy.deepcopy(prefix_cache) if prefix_cache is not None else DynamicCache()
                        mask = torch.ones(1, n_prefix + tq, dtype=torch.long, device=device)
                        out = model.model(input_ids=q_ids, past_key_values=cache, use_cache=True, attention_mask=mask)
                        tok_id = model.lm_head(out.last_hidden_state[:, -1]).argmax(-1, keepdim=True)
                        if device == "cuda":
                            torch.cuda.synchronize()
                        t0 = time.perf_counter()
                        for _ in range(args.decode_tokens):
                            mask = torch.cat([mask, mask[:, :1]], 1)
                            out = model.model(input_ids=tok_id, past_key_values=out.past_key_values, use_cache=True, attention_mask=mask)
                            tok_id = model.lm_head(out.last_hidden_state[:, -1]).argmax(-1, keepdim=True)
                        if device == "cuda":
                            torch.cuda.synchronize()
                        times.append(1e3 * (time.perf_counter() - t0) / args.decode_tokens)
                finally:
                    for h in hs:
                        h.remove()
                return sorted(times[1:])[1]

            t_cached = timed(cached, args.repeats) - timed(copy_only, args.repeats)   # the copy keeps the cache reusable
            t_unc = timed(uncached, args.repeats)
            kv_bytes = 2 * L * tc * layers[0].self_attn.k_proj.out_features * torch.finfo(dt).bits // 8
            row = {"query_tokens": tq, "context_tokens": tc, "ms": {
                "cached": 1e3 * t_cached, "uncached": 1e3 * t_unc, "bare": 1e3 * t_bare, "attention_only": 1e3 * t_attn,
                "record": 1e3 * t_record, "adapted_full": 1e3 * t_dense, **{f"adapted_rank{r}": 1e3 * t for r, t in t_low.items()},
                "solve_all_layers": 1e3 * t_solve},
                "record_over_cached": t_record / t_cached, "record_over_uncached": t_record / t_unc,
                "bare_over_cached": t_bare / t_cached, "context_cache_MB": kv_bytes / 2 ** 20}
            if args.decode_tokens:
                row["decode_ms_per_token"] = {"cached_context": decode_ms(past, tc, False), "no_context_adapter": decode_ms(None, 0, True),
                                              "no_context_bare": decode_ms(None, 0, False)}
            rows.append(row)
            print(json.dumps(row), flush=True)
            past = None
            torch.cuda.empty_cache()
    sums = L * (d_in * d_in + d_in * d_out) * (8 if args.sum_dtype == "float64" else 4)
    mem = {"layers": L, "d_in": d_in, "d_out": d_out, "running_sums_GB": sums / 2 ** 30,
           "adapter_full_MB": L * d_in * d_out * torch.finfo(dt).bits / 8 / 2 ** 20,
           **{f"adapter_rank{r}_MB": L * r * (d_in + d_out) * torch.finfo(dt).bits / 8 / 2 ** 20 for r in args.ranks}}
    print(json.dumps(mem), flush=True)
    if args.out:
        import os
        path = os.path.join(args.out, "bench.json") if os.path.isdir(args.out) or not args.out.endswith(".json") else args.out
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        open(path, "w").write(json.dumps({"rows": rows, "memory": mem, "model": args.model, "dtype": args.dtype, "sum_dtype": args.sum_dtype}))


if __name__ == "__main__":
    main()
