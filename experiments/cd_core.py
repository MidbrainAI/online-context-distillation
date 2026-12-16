"""Prompt construction, attention masks, logit comparisons and greedy generation."""
from __future__ import annotations

from dataclasses import dataclass

import torch

# (prefix, suffix, stop token) per chat format. The instruction always opens the user turn.
TEMPLATES = {"gemma": ("<bos><start_of_turn>user\n", "<end_of_turn>\n<start_of_turn>model\n", "<end_of_turn>"),
             "chatml": ("<|im_start|>user\n", "<|im_end|>\n<|im_start|>assistant\n", "<|im_end|>")}


TEMPLATES["mistral"] = ("<s>[INST] ", " [/INST]", "</s>")
TEMPLATES["chatml_nothink"] = ("<|im_start|>user\n", "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", "<|im_end|>")
# Plain text completion, no chat turns. The leading token gives every sequence the same first
# position whether or not the context is present; without it the first query token becomes the
# sequence start in the uninstructed run and has a completely different hidden state.
TEMPLATES["raw"] = ("<|endoftext|>", "", "<|endoftext|>")
JOIN = {"text": "\n\n"}       # text between the removable context and the request
OVERRIDE = {"name": None}     # set to a TEMPLATES key to force a format (e.g. Qwen3 models with a thinking mode)


def load_tokenizer(path):
    """AutoTokenizer, falling back to the tokenizer.json alone. Mistral-7B-Instruct-v0.3 sets
    `add_prefix_space`, which makes transformers rebuild the tokenizer from the sentencepiece
    file and fail where sentencepiece or protobuf is not installed."""
    from transformers import AutoTokenizer, PreTrainedTokenizerFast
    try:
        tok = AutoTokenizer.from_pretrained(path)
    except (ImportError, ValueError):
        tok = PreTrainedTokenizerFast.from_pretrained(path)
    if tok.pad_token_id is None:        # Mistral has none; padded positions are masked anyway
        tok.pad_token = tok.unk_token or tok.eos_token
    return tok


def template(tok) -> tuple[str, str, str]:
    if OVERRIDE["name"] == "raw":       # the model's own start token where it has one
        return (tok.bos_token or "<|endoftext|>", "", tok.eos_token or "<|endoftext|>")
    if OVERRIDE["name"]:
        return TEMPLATES[OVERRIDE["name"]]
    vocab = tok.get_vocab()
    return TEMPLATES["gemma" if "<start_of_turn>" in vocab else "chatml" if "<|im_start|>" in vocab else "mistral"]


@dataclass
class Prompt:
    ids: list[int]      # prefix + instruction + request (+ response)
    start: int          # instruction span [start, end)
    end: int
    resp: int           # index of the first response token (== len(ids) if none)

    def without_instruction(self) -> list[int]:
        return self.ids[: self.start] + self.ids[self.end:]


def build_prompt(tok, instruction: str | None, request: str, response_ids: list[int] | None = None) -> Prompt:
    def enc(text: str) -> list[int]:
        return tok(text, add_special_tokens=False)["input_ids"]

    head, tail, _ = template(tok)
    prefix = enc(head)
    instr = enc(instruction + JOIN["text"]) if instruction else []
    rest = enc(request + tail)
    ids = prefix + instr + rest
    resp = len(ids)
    return Prompt(ids + list(response_ids or []), len(prefix), len(prefix) + len(instr), resp)


def decoder_layers(model):
    return model.model.layers


def block_matrix(n: int, start: int, end: int, device) -> torch.Tensor:
    """True where a query row (at or after `end`) must not see an instruction key column."""
    block = torch.zeros(n, n, dtype=torch.bool, device=device)
    block[end:, start:end] = True
    return block


def compare(teacher: torch.Tensor, student: torch.Tensor, first: int) -> dict[str, float]:
    """Teacher and student logits aligned on positions at and after the instruction end.
    KL and top-1 are over positions that predict response tokens, starting at `first`."""
    teacher, student = teacher.cpu(), student.cpu()      # vocabulary-sized doubles do not fit a small GPU
    t = teacher[first:-1].double().log_softmax(-1)
    s = student[first:-1].double().log_softmax(-1)
    kl = (t.exp() * (t - s)).sum(-1)
    return {"kl": kl.mean().item(), "kl_max": kl.max().item(),
            "top1": (t.argmax(-1) == s.argmax(-1)).double().mean().item(),
            "max_abs_logit_diff": (teacher - student).abs().max().item()}


@torch.no_grad()
def generate(model, tok, prompts: list[list[int]], max_new_tokens: int, batch_size: int,
             quiet: bool = False) -> list[list[int]]:
    device = next(model.parameters()).device
    order = sorted(range(len(prompts)), key=lambda i: -len(prompts[i]))
    out: list[list[int] | None] = [None] * len(prompts)
    stops = {tok.eos_token_id, tok.convert_tokens_to_ids(template(tok)[2])}
    for b in range(0, len(order), batch_size):
        idx = order[b:b + batch_size]
        width = max(len(prompts[i]) for i in idx)
        ids = torch.full((len(idx), width), tok.pad_token_id, dtype=torch.long)
        mask = torch.zeros_like(ids)
        for row, i in enumerate(idx):
            ids[row, width - len(prompts[i]):] = torch.tensor(prompts[i])
            mask[row, width - len(prompts[i]):] = 1
        gen = model.generate(input_ids=ids.to(device), attention_mask=mask.to(device), do_sample=False,
                             max_new_tokens=max_new_tokens, pad_token_id=tok.pad_token_id,
                             eos_token_id=sorted(stops))
        for row, i in enumerate(idx):
            new = gen[row, width:].tolist()
            cut = next((k for k, t in enumerate(new) if t in stops), len(new))
            out[i] = new[:cut]
        if not quiet:
            print(f"[generate] {min(b + batch_size, len(order))}/{len(order)}", flush=True)
    return out  # type: ignore[return-value]

