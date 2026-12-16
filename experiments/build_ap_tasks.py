"""Build data/ap_tasks.jsonl: the 12 classification tasks of the Attention-Patching paper
(arXiv 2611.30690), with its Table 4 templates.

Per task: 5 demonstrations per class and 25 calibration examples per class from the training
split (disjoint), 100 validation instances from the training split, and up to 500 test
instances from the evaluation split (the test split where it has labels, else validation).
Each row has `prompt` (the filled template, ending in "Answer:") and `label` (the answer
word). The paper does not say how the answer follows the template or how demonstrations are
joined; the trailing "Answer:" line is our choice. Texts are cut to 60 words.
"""
import json
import random
import sys
from pathlib import Path

from datasets import load_dataset

W = 60
LETTERS = "ABCDEFGH"
# Prompt style. "options": the Table 4 template as printed, option list included, then an
# "Answer:" line (first version, file ap_tasks.jsonl). "plain": the bracketed list is read as
# the set of candidate labels, not as prompt text, so the prompt ends at the field name
# ("Review: ...;" / "Sentiment:") and the label follows directly (file ap_tasks_plain.jsonl).
STYLE = sys.argv[1] if len(sys.argv) > 1 else "options"
# Draw: which demonstrations, calibration and validation examples are sampled from the training
# split. The test instances are the same for every draw. The paper uses seeds 42-46.
DRAW = int(sys.argv[2]) if len(sys.argv) > 2 else 42


def field(prefix: str, text: str, ask: str, options: str) -> str:
    return f"{prefix}: {cut(text)};\n{ask}: {options}" if STYLE == "options" else f"{prefix}: {cut(text)};\n{ask}:"


def finish(prompt: str) -> str:
    return prompt + "\nAnswer:" if STYLE == "options" else prompt


def cut(text: str) -> str:
    return " ".join(str(text).split()[:W])


def letters(question: str, options: list[str], head: str = "Question") -> str:
    body = "; ".join(f"{LETTERS[i]}. {cut(o)}" for i, o in enumerate(options))
    used = LETTERS[: len(options)]
    lead = f"{head}: {cut(question)}; " if head else f"{cut(question)}; "
    if STYLE == "options":
        return f"{lead}{body};\nAnswer ({'/'.join(used)}); Options: [{', '.join(used)}]"
    return f"{lead}{body};\nAnswer ({'/'.join(used)}):"


def arc_answer(r) -> str:
    labels = r["choices"]["label"]
    return LETTERS[labels.index(r["answerKey"])]


TASKS = {
    "ag_news": dict(repo="SetFit/ag_news", test="test",
                    prompt=lambda r: field("News", r["text"], "Type", "[World, Sports, Business, Technology]"),
                    label=lambda r: {"World": "World", "Sports": "Sports", "Business": "Business", "Sci/Tech": "Technology"}[r["label_text"]]),
    "sst2": dict(repo="SetFit/sst2", test="test",
                 prompt=lambda r: field("Review", r["text"], "Sentiment", "[negative, positive]"), label=lambda r: r["label_text"]),
    "trec": dict(repo="SetFit/TREC-QC", test="test",
                 prompt=lambda r: field("Question", r["text"], "Answer Type", "[Abbreviation, Entity, Description, Person, Location, Number]"),
                 label=lambda r: {"ABBR": "Abbreviation", "ENTY": "Entity", "DESC": "Description", "HUM": "Person",
                                  "LOC": "Location", "NUM": "Number"}[r["label_coarse_original"]]),
    "csqa": dict(repo="tau/commonsense_qa", test="validation",
                 prompt=lambda r: letters(r["question"], r["choices"]["text"]), label=lambda r: r["answerKey"]),
    "piqa": dict(repo="nthngdy/piqa", test="validation",
                 prompt=lambda r: letters(r["goal"], [r["sol1"], r["sol2"]], "Goal"), label=lambda r: LETTERS[int(r["label"])]),
    "sst5": dict(repo="SetFit/sst5", test="test",
                 prompt=lambda r: field("Sentence", r["text"], "Sentiment", "[terrible, negative, neutral, positive, great]"),
                 label=lambda r: {"very negative": "terrible", "negative": "negative", "neutral": "neutral", "positive": "positive",
                                  "very positive": "great"}[r["label_text"]]),
    "mr": dict(repo="cornell-movie-review-data/rotten_tomatoes", test="test",
               prompt=lambda r: field("Review", r["text"], "Sentiment", "[negative, positive]"),
               label=lambda r: ["negative", "positive"][int(r["label"])]),
    "mrpc": dict(repo="SetFit/mrpc", test="test",
                 prompt=lambda r: f"{cut(r['text1'])} / {cut(r['text2'])}; A. Paraphrase; B. Not paraphrase;\nAnswer (A/B)"
                 + ("; Options: [A, B]" if STYLE == "options" else ":"),
                 label=lambda r: "A" if int(r["label"]) == 1 else "B"),
    "cb": dict(repo="aps/super_glue", name="cb", test="validation",
               prompt=lambda r: f"{cut(r['premise'])} / {cut(r['hypothesis'])}; A. Entailment; B. Contradiction; C. Neutral;\nAnswer (A/B/C)"
               + ("; Options: [A, B, C]" if STYLE == "options" else ":"),
               label=lambda r: LETTERS[int(r["label"])]),
    "copa": dict(repo="aps/super_glue", name="copa", test="validation",
                 prompt=lambda r: letters(r["premise"] + (" What was the cause?" if r["question"] == "cause" else " What happened as a result?"),
                                          [r["choice1"], r["choice2"]], ""),
                 label=lambda r: LETTERS[int(r["label"])]),
    "creak": dict(repo="amydeng2000/CREAK", test="validation",
                  prompt=lambda r: f"Claim: {cut(r['sentence'])}; Label: yes / no;\nOptions: [yes, no]" if STYLE == "options"
                  else f"Claim: {cut(r['sentence'])};\nLabel (yes/no):",
                  label=lambda r: "yes" if str(r["label"]).lower() == "true" else "no"),
    # ARC-Easy, read from the repository's parquet files (the named configuration needs loader code).
    "ai2sci": dict(repo="parquet", files={s: f"hf://datasets/allenai/ai2_arc/ARC-Easy/{s}-*.parquet" for s in ("train", "test")}, test="test",
                   prompt=lambda r: letters(r["question"], r["choices"]["text"]), label=arc_answer),
}
DEMOS, CALIB, VAL, TEST = 5, 25, 100, 500
# Optional third argument: also write up to this many further training rows per task with role
# "stream" (natural label mix, disjoint from the other roles) for the online runs. The other
# roles are unchanged; the file gets the suffix "_stream".
STREAM = int(sys.argv[3]) if len(sys.argv) > 3 else 0

out = []
for name, t in TASKS.items():
    if "files" in t:
        data = load_dataset(t["repo"], data_files=t["files"])
    else:
        data = load_dataset(t["repo"], t["name"]) if "name" in t else load_dataset(t["repo"])

    def rows(split, seed):
        rng = random.Random(f"{name}-{seed}")
        items = []
        for r in data[split]:
            try:
                items.append({"task": name, "prompt": finish(t["prompt"](r)), "label": t["label"](r)})
            except (KeyError, ValueError, IndexError):
                continue                     # unlabeled or malformed row
        rng.shuffle(items)
        return items

    train, test = rows("train", DRAW), rows(t["test"], "test")
    labels = sorted({r["label"] for r in train})
    by = {lab: [r for r in train if r["label"] == lab] for lab in labels}
    used = set()
    for lab in labels:
        for role, a, b in (("demo", 0, DEMOS), ("calib", DEMOS, DEMOS + CALIB)):
            for r in by[lab][a:b]:
                out.append({**r, "role": role})
                used.add(r["prompt"])
    rest = [r for r in train if r["prompt"] not in used]
    out += [{**r, "role": "val"} for r in rest[:VAL]]
    out += [{**r, "role": "stream"} for r in rest[VAL:VAL + STREAM]]
    out += [{**r, "role": "test"} for r in test[:TEST]]
    counts = {role: sum(1 for r in out if r["task"] == name and r["role"] == role) for role in ("demo", "calib", "val", "stream", "test")}
    print(name, labels, counts)
Path(__file__).parent.joinpath(f"data/ap_tasks_{STYLE}_s{DRAW}{'_stream' if STREAM else ''}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out))
print(len(out))
