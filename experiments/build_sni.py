"""Super-NaturalInstructions test tasks as standing instruction contexts (data/bench_sni.jsonl).

The context is the task's written definition; requests are the task's inputs, each served once;
the test is further inputs of the same task. Metric: ROUGE-L against the task's reference
outputs (the benchmark's own metric; the original context-distillation paper, Snell et al.,
reports Rouge-L on these tasks). Chat prompt: the definition opens the user turn, the input
follows. Inputs longer than --words are skipped so that the stream stays cheap.

There is no "other" bucket: with an instruction in the prompt the model applies it to whatever
follows, so "requests the context does not concern" is not defined for this benchmark.

    python build_sni.py [--tasks ...] [--stream 300] [--test 100]
"""
import argparse
import json
import random
from pathlib import Path

from huggingface_hub import hf_hub_download, list_repo_files

HERE = Path(__file__).parent
REPO = "Muennighoff/natural-instructions"
DEFAULT = ["task035_winogrande_question_modification_person", "task1195_disflqa_disfluent_to_fluent_conversion",
           "task677_ollie_sentence_answer_comparative_text_generation", "task957_e2e_nlg_text_generation_generate",
           "task614_glucose_cause_event_detection", "task670_ambigqa_question_generation",
           "task1342_amazon_us_reviews_title", "task418_persent_title_generation"]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--tasks", nargs="*", default=DEFAULT)
    p.add_argument("--stream", type=int, default=300)
    p.add_argument("--test", type=int, default=100)
    p.add_argument("--words", type=int, default=150)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    files = [f for f in list_repo_files(REPO, repo_type="dataset") if f.startswith("test/")]
    rng, units = random.Random(args.seed), []
    for task in args.tasks:
        name = next((f for f in files if task in f), None)
        if name is None:
            print("not found:", task)
            continue
        rows = [json.loads(l) for l in open(hf_hub_download(REPO, name, repo_type="dataset"))]
        by_input = {}
        for r in rows:                                           # several references per input
            if len(r["inputs"].split()) <= args.words:
                by_input.setdefault(r["inputs"], []).append(r["targets"] if isinstance(r["targets"], str) else r["targets"][0])
        items = [{"prompt": k, "answers": sorted(set(v)), "bucket": "in_context"} for k, v in by_input.items()]
        rng.shuffle(items)
        if len(items) < args.test + 50:
            print("too few short inputs:", task, len(items))
            continue
        units.append({"unit": "sni/" + task.split("_")[0], "task": task, "kind": "instruction", "metric": "rougeL", "max_new_tokens": 64,
                      "context": rows[0]["definition"].strip(), "test": items[: args.test], "stream": items[args.test: args.test + args.stream]})
        print(task, "definition words", len(rows[0]["definition"].split()), "stream", len(units[-1]["stream"]), "test", args.test,
              "| e.g.", repr(items[0]["prompt"][:70]), "->", repr(items[0]["answers"][0][:50]))
    units = [u for u in units if u["unit"] != "sni/task1342"]  # preserve the original shuffle sequence
    (HERE / "data" / "bench_sni.jsonl").write_text("".join(json.dumps(u, ensure_ascii=False) + "\n" for u in units))


if __name__ == "__main__":
    main()
