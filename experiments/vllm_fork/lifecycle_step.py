"""One context, start to finish, in the patched engine with the per-block adapter update.

  1. the unchanged model answers the test requests with the prompt (prefix-cached) and without it;
  2. recording is switched on and the stream is served with the prompt, the adapter being updated as it goes;
  3. after `switch` requests the adapter is merged into the output projections and recording stops;
  4. the test requests are answered without the prompt.

    lifecycle_step.py <model> <prompts.pt> <test.json> <out dir> [switch after] [concurrency]
"""
import json, os, sys, time
import torch
model, prompts, test, out = sys.argv[1:5]
switch = int(sys.argv[5]) if len(sys.argv) > 5 else 70
conc = int(sys.argv[6]) if len(sys.argv) > 6 else 16
P, T = torch.load(prompts), json.load(open(test))
os.makedirs(out, exist_ok=True)
ctl = os.path.join(out, "ocd")
os.environ.update(OCD_PRE=str(P["pre"]), OCD_CTX=str(P["end"] - P["pre"]), OCD_DUMP=ctl, OCD_LEARN="0")
os.environ.setdefault("OCD_RESP_W", "0.45")
from vllm import LLM, SamplingParams
if __name__ == "__main__":
    llm = LLM(model=model, dtype="float16", max_model_len=6000, gpu_memory_utilization=0.6, tokenizer_mode="hf",
              config_format="hf", load_format="hf", enable_prefix_caching=True, max_num_batched_tokens=8192)
    log, texts = {}, {}
    sp_test = SamplingParams(max_tokens=T["max_new_tokens"], temperature=0)
    tiny = SamplingParams(max_tokens=2, temperature=0)

    def control(spec: dict) -> dict:
        if os.path.exists(ctl + ".done"):
            os.remove(ctl + ".done")
        json.dump(spec, open(ctl + ".cmd", "w"))
        t = time.time()
        llm.generate([{"prompt_token_ids": P["ids"][0][:8]}], tiny, use_tqdm=False)       # the command runs at the next step
        return {**json.load(open(ctl + ".done")), "wall_s": time.time() - t}

    def arm(name: str, key: str) -> None:
        t = time.time()
        outs = llm.generate([{"prompt_token_ids": it[key]} for it in T["items"]], sp_test, use_tqdm=False)
        dt = time.time() - t
        texts[name] = [o.outputs[0].text for o in outs]
        n = sum(len(o.outputs[0].token_ids) for o in outs)
        log[name] = {"s": dt, "tokens": n, "tokens_per_s": n / dt}
        print("ARM", name, json.dumps(log[name]), flush=True)

    def fixed(name: str, ids: list, n_conc: int, tokens: int = 128) -> None:
        """Decode speed: n_conc requests, fixed output length, after one untimed round."""
        sp = SamplingParams(max_tokens=tokens, min_tokens=tokens, temperature=0)
        reqs = [{"prompt_token_ids": x} for x in ids[:n_conc]]
        llm.generate(reqs, sp, use_tqdm=False)
        t = time.time()
        llm.generate(reqs, sp, use_tqdm=False)
        dt = time.time() - t
        log.setdefault("speed", {})[f"{name}/c{n_conc}"] = {"s": dt, "tokens_per_s": n_conc * tokens / dt, "ms_per_step": 1e3 * dt / tokens}
        print("SPEED", name, n_conc, json.dumps(log["speed"][f"{name}/c{n_conc}"]), flush=True)

    with_ids, bare_ids = [it["with_ids"] for it in T["items"]], [it["bare_ids"] for it in T["items"]]
    arm("prompt", "with_ids")
    arm("bare", "bare_ids")
    for c in (1, conc, 64):
        fixed("prompt", with_ids, c)
        fixed("bare", bare_ids, c)
    sp = SamplingParams(max_tokens=T["max_new_tokens"], temperature=0, stop=["Question:"])

    def stream(name: str, ids: list) -> list:
        reqs = [{"prompt_token_ids": x} for x in ids]
        t, texts_, n_tok = time.time(), [], 0
        for i in range(0, len(reqs), conc):
            outs = llm.generate(reqs[i:i + conc], sp, use_tqdm=False)
            texts_ += [o.outputs[0].text for o in outs]
            n_tok += sum(len(o.outputs[0].token_ids) for o in outs)
        dt = time.time() - t
        log[name] = {"requests": len(reqs), "s": dt, "tokens": n_tok, "tokens_per_s": n_tok / dt, "prompt_tokens": sum(len(x) - P["end"] for x in ids)}
        print("STREAM", name, json.dumps(log[name]), flush=True)
        return texts_

    stream("stream_plain", P["ids"][switch: 2 * switch])          # other requests, same context, nothing recorded
    log["learn_on"] = control({"op": "learn", "on": True})
    print("LEARN", json.dumps(log["learn_on"]), flush=True)
    served = stream("stream", P["ids"][:switch])
    log["stream_stats"] = control({"op": "flush"})
    if os.environ.get("LIFE_SPEED_LEARNING"):
        for c in (1, conc, 64):
            fixed("prompt+learning", with_ids, c)
    log["merge"] = control({"op": "merge"})
    print("MERGED", json.dumps(log), flush=True)
    arm("adapter", "bare_ids")
    for c in (1, conc, 64):
        fixed("adapter", bare_ids, c)
    log["end"] = control({"op": "flush"})
    json.dump({"log": log, "texts": texts, "served": served}, open(os.path.join(out, "lifecycle.json"), "w"))
    print("DONE", json.dumps(log), flush=True)
