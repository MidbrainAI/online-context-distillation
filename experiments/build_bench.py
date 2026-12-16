"""Build data/bench_<name>.jsonl for run_online_bench.py: known benchmarks recast as a standing
context plus a stream of requests.

One row per unit: {"unit", "kind", "metric", "context", "max_new_tokens",
"stream": [...], "test": [...]}; each request is {"prompt", "answers": [...], "bucket"} with
bucket "in_context" (the context concerns it) or "other" (it does not).

squad   SQuAD v1.1 validation, grouped by article so that many questions share a context: the
        context is the article's first passages up to a word budget; requests are the questions
        about those passages (70% stream, 30% test). "Other" requests are questions about a
        different article, whose passages are NOT in the context (closed book for both models).
        Metric: token F1 against the gold answers (SQuAD definition).
gsm8k   GSM8K: the context is a set of worked demonstrations from the training split; requests
        are further training questions (stream) and test questions (test). "Other" requests are
        SQuAD-style closed-book questions. Metric: the last number in the response equals the
        gold answer.

    python build_bench.py squad [--units 8] [--words 1200]
    python build_bench.py gsm8k [--shots 8]
"""
import argparse
import json
import random
import re
from collections import defaultdict
from pathlib import Path

from datasets import load_dataset

HERE = Path(__file__).parent
QA = "Answer the question with a short phrase.\nQuestion: {q}"
# The request is the bare problem: the demonstrations in the context are what tell the model to reason step by
# step and to end with "#### <number>". (A first version put those instructions in the request, which left the
# in-context model no better than the model without the context: 0.61-0.63 against 0.59-0.63 on Gemma-2-2b.)
MATH = "{q}"


def squad_articles():
    arts = defaultdict(lambda: defaultdict(list))            # title -> passage -> questions
    for r in load_dataset("rajpurkar/squad", split="validation"):
        arts[r["title"]][r["context"]].append({"q": r["question"], "answers": sorted(set(r["answers"]["text"]))})
    return arts


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("name", choices=["squad", "gsm8k", "commongen"])
    p.add_argument("--recipe", default="chat", choices=["chat", "raw"],
                   help="raw: plain text completion, requests are 'Question: ...\\nAnswer:' and the context is the bare "
                        "demonstrations (GSM8K only). On Mistral-7B this is the recipe in which the demonstrations help: "
                        "0.17 without them, 0.67 with them (chat: 0.38 and 0.45), 60 problems, 4 December 2026.")
    p.add_argument("--tag", default="", help="suffix for the output file name, so that variants do not overwrite the standard files")
    p.add_argument("--units", type=int, default=8)
    p.add_argument("--words", type=int, default=1200, help="word budget of a SQuAD context")
    p.add_argument("--shots", type=int, default=8)
    p.add_argument("--stream", type=int, default=400)
    p.add_argument("--test", type=int, default=150)
    p.add_argument("--other-share", type=float, default=0.25)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    rng = random.Random(args.seed)
    arts = squad_articles()
    titles = sorted(arts)
    rng.shuffle(titles)
    units = []

    raw = args.recipe == "raw" or args.name == "commongen"
    wrap = (lambda q: f"Question: {q}\nAnswer:") if raw else (lambda q: q)

    def closed_book(title: str, n: int) -> list[dict]:
        qs = [q for passage in arts[title].values() for q in passage]
        return [{"prompt": wrap(q["q"]) if raw else QA.format(q=q["q"]), "answers": q["answers"], "bucket": "other"}
                for q in rng.sample(qs, min(n, len(qs)))]

    if args.name == "squad":
        for i, title in enumerate(titles[: args.units]):
            passages, words = [], 0
            for text in arts[title]:
                if words + len(text.split()) > args.words and passages:
                    break
                passages.append(text)
                words += len(text.split())
            reqs = [{"prompt": QA.format(q=q["q"]), "answers": q["answers"], "bucket": "in_context"} for t in passages for q in arts[title][t]]
            rng.shuffle(reqs)
            cut = max(int(0.7 * len(reqs)), len(reqs) - args.test)
            other = closed_book(titles[(i + 1) % len(titles)], int(args.other_share * len(reqs)) + 40)
            stream = reqs[:cut] + other[40:]
            rng.shuffle(stream)
            units.append({"unit": f"squad/{title}", "kind": "document", "metric": "f1", "max_new_tokens": 24,
                          "context": "\n\n".join(passages), "stream": stream, "test": reqs[cut:] + other[:40]})
    elif args.name == "gsm8k":
        train = list(load_dataset("openai/gsm8k", "main", split="train"))
        test = list(load_dataset("openai/gsm8k", "main", split="test"))
        rng.shuffle(train)
        rng.shuffle(test)
        gold = lambda r: [r["answer"].split("####")[-1].strip().replace(",", "")]
        for u in range(min(args.units, 4)):
            demos = train[u * 500: u * 500 + args.shots]
            pool = train[u * 500 + args.shots: (u + 1) * 500]
            context = ("" if raw else "Examples of how to answer:\n\n") + ("\n\n".join(
                f"Question: {r['question']}\nAnswer: {re.sub(r'<<[^>]*>>', '', r['answer'])}" for r in demos))
            other = closed_book(titles[u], int(args.other_share * args.stream) + 40)
            stream = [{"prompt": wrap(MATH.format(q=r["question"])), "answers": gold(r), "bucket": "in_context"} for r in pool[: args.stream]] + other[40:]
            rng.shuffle(stream)
            tests = [{"prompt": wrap(MATH.format(q=r["question"])), "answers": gold(r), "bucket": "in_context"} for r in test[u * args.test: (u + 1) * args.test]]
            units.append({"unit": f"gsm8k/{u}", "kind": "few-shot", "metric": "number", "max_new_tokens": 256 if raw else 320,
                          **({"template": "raw", "stop": r"\n\s*Question:", "keep_stop": True} if raw else {}),
                          "context": context, "stream": stream, "test": tests + other[:40]})
    if args.name == "commongen":
        # CommonGen (allenai/common_gen): write one sentence using all the given concepts. Plain completion.
        # Context: demonstrations from the training split; stream: further training concept sets; test:
        # validation concept sets, each with several reference sentences. Metric: ROUGE-L F1, best reference.
        units = []
        tr = list(load_dataset("allenai/common_gen", split="train"))
        refs = defaultdict(lambda: {"concepts": None, "targets": []})
        for r in load_dataset("allenai/common_gen", split="validation"):
            refs[r["concept_set_idx"]]["concepts"] = r["concepts"]
            refs[r["concept_set_idx"]]["targets"].append(r["target"])
        seen, train_sets = set(), []
        for r in tr:
            if r["concept_set_idx"] not in seen:
                seen.add(r["concept_set_idx"])
                train_sets.append(r)
        rng.shuffle(train_sets)
        vals = list(refs.values())
        rng.shuffle(vals)
        ask = lambda c: f"Concepts: {', '.join(c)}\nSentence:"
        for u in range(min(args.units, 4)):
            block = train_sets[u * 1000: (u + 1) * 1000]
            demos, pool = block[: args.shots], block[args.shots:]
            context = "\n\n".join(f"{ask(r['concepts'])} {r['target']}" for r in demos)
            other = closed_book(titles[u], int(args.other_share * args.stream) + 40)
            stream = [{"prompt": ask(r["concepts"]), "answers": [r["target"]], "bucket": "in_context"} for r in pool[: args.stream]] + other[40:]
            rng.shuffle(stream)
            tests = [{"prompt": ask(v["concepts"]), "answers": v["targets"], "bucket": "in_context"} for v in vals[u * args.test: (u + 1) * args.test]]
            units.append({"unit": f"commongen/{u}", "kind": "few-shot", "metric": "rougeL", "max_new_tokens": 48,
                          "template": "raw", "stop": r"\n", "keep_stop": True, "context": context, "stream": stream, "test": tests + other[:40]})
    out = HERE / "data" / f"bench_{args.name}{'_raw' if raw and args.name == 'gsm8k' else ''}{args.tag}.jsonl"
    out.write_text("".join(json.dumps(u, ensure_ascii=False) + "\n" for u in units))
    for u in units:
        print(u["unit"], "context words", len(u["context"].split()), "stream", len(u["stream"]), "test", len(u["test"]),
              "in-context test", sum(r["bucket"] == "in_context" for r in u["test"]))


if __name__ == "__main__":
    main()
