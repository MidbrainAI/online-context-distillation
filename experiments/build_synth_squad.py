"""SQuAD with synthesised questions as the stream (offline variant; the user's suggestion of 4 December 2026).

The online method only learns what the served requests touch, so on held-out questions about a
document it recovers almost nothing (SQuAD, 3 December). Doc-to-LoRA and related work get
around this by generating questions about the document. Here the model itself writes questions
about each passage of an article; those are the stream (the in-context model answers them with
the article in its prompt, as in any other unit), and ALL the article's real SQuAD questions
are the test. This is not the streaming setting: it is a way to distil a document offline with
the same machinery.

    python build_synth_squad.py --model <path> [--unit 0] [--per-passage 20]
writes data/bench_squad_synth.jsonl (one unit per article requested).
"""
import argparse
import json
import re
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

import cd_core
from cd_core import generate

HERE = Path(__file__).parent
ASK = ("Write {k} different questions about the passage below. Each question must be answerable with a short phrase taken "
       "from the passage, and together they should cover every fact in it. One question per line, no numbering, no answers."
       "\n\nPassage:\n{p}")
QA = "Answer the question with a short phrase.\nQuestion: {q}"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--dtype", default="float16")
    p.add_argument("--template", default=None)
    p.add_argument("--units", type=int, nargs="*", default=[0], help="which units of bench_squad.jsonl")
    p.add_argument("--per-passage", type=int, default=20)
    p.add_argument("--rounds", type=int, default=1, help="ask this many times per passage (later rounds sample)")
    args = p.parse_args()
    cd_core.OVERRIDE["name"] = args.template
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = cd_core.load_tokenizer(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=getattr(torch, args.dtype)).to(device).eval()
    source = [json.loads(l) for l in (HERE / "data" / "bench_squad.jsonl").read_text().splitlines()]
    out = []
    for i in args.units:
        unit = source[i]
        passages = unit["context"].split("\n\n")
        prompts = [cd_core.build_prompt(tok, None, ASK.format(k=args.per_passage, p=text)).ids for text in passages]
        texts = [tok.decode(o) for o in generate(model, tok, prompts, 40 * args.per_passage, 4, quiet=True)]
        questions = []
        for text in texts:
            for line in text.splitlines():
                line = re.sub(r"^\s*(?:[-*\d.)]+\s*)+", "", line).strip().strip("*").strip()
                if line.endswith("?") and 15 < len(line) < 300 and line not in questions:
                    questions.append(line)
        real = [r for r in unit["stream"] + unit["test"] if r["bucket"] == "in_context"]
        other = [r for r in unit["test"] if r["bucket"] == "other"]
        other_stream = [r for r in unit["stream"] if r["bucket"] == "other"]
        stream = [{"prompt": QA.format(q=q), "answers": [""], "bucket": "in_context"} for q in questions]
        # interleave the unrelated closed-book questions as before, about one in five
        mixed, k = [], 0
        for j, r in enumerate(stream):
            mixed.append(r)
            if j % 4 == 3 and k < len(other_stream):
                mixed.append(other_stream[k])
                k += 1
        out.append({**unit, "unit": unit["unit"] + "/synth", "stream": mixed, "test": real + other})
        print(unit["unit"], "passages", len(passages), "synthesised questions", len(questions), "real test questions", len(real), flush=True)
        for q in questions[:5]:
            print("   ", q)
    (HERE / "data" / "bench_squad_synth.jsonl").write_text("".join(json.dumps(u, ensure_ascii=False) + "\n" for u in out))


if __name__ == "__main__":
    main()
