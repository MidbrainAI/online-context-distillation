import re
import string
from collections import Counter


def normalise(text: str) -> list[str]:
    text = "".join(ch for ch in text.lower() if ch not in set(string.punctuation))
    return re.sub(r"\b(a|an|the)\b", " ", text).split()


def f1(pred: str, golds: list[str]) -> float:
    best, p = 0.0, normalise(pred)
    for gold in golds:
        g = normalise(gold)
        same = sum((Counter(p) & Counter(g)).values())
        if same:
            pr, rc = same / len(p), same / len(g)
            best = max(best, 2 * pr * rc / (pr + rc))
    return best


def number(pred: str, golds: list[str]) -> float:
    """GSM8K: the number that follows the first "####" if there is one, else the last number in
    the response. (Taking the last number after the last "####" scored run-on text: a plain-
    completion model often continues with another example after its answer.)"""
    pred = re.split(r"\n\s*Question:", pred)[0]
    if "####" in pred:
        found = re.findall(r"-?\d[\d,]*\.?\d*", pred.split("####", 1)[1])[:1]
    else:
        found = re.findall(r"-?\d[\d,]*\.?\d*", pred)[-1:]
    if not found:
        return 0.0
    try:
        return float(abs(float(found[0].replace(",", "").rstrip(".")) - float(golds[0])) < 1e-6)
    except ValueError:
        return 0.0


def rouge_l(pred: str, golds: list[str]) -> float:
    """ROUGE-L F1 on lower-cased word tokens, best over the references."""
    p, best = re.findall(r"\w+", pred.lower()), 0.0
    for gold in golds:
        g = re.findall(r"\w+", gold.lower())
        if not p or not g:
            continue
        row = [0] * (len(g) + 1)
        for x in p:                                      # longest common subsequence, one row at a time
            prev = 0
            for j, y in enumerate(g, 1):
                prev, row[j] = row[j], prev + 1 if x == y else max(row[j], row[j - 1])
        lcs = row[-1]
        if lcs:
            pr, rc = lcs / len(p), lcs / len(g)
            best = max(best, 2 * pr * rc / (pr + rc))
    return best


METRICS = {"f1": f1, "number": number, "rougeL": rouge_l}
