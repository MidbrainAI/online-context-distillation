"""Block replay and end-to-end LoRA for the matched offline comparison."""
from __future__ import annotations

import random
from contextlib import contextmanager

import torch
from torch import nn

from cd_core import Prompt, block_matrix, decoder_layers

FIT = {"err": 0.0, "base": 0.0}
VPOS = {"on": False}                # run instructed passes with deployment positions for the request tokens


def position_ids(prompt: Prompt, device) -> torch.Tensor:
    """Normally 0..T-1. With VPOS on, request and response tokens get the positions they will
    have once the instruction text is removed, and the instruction tokens get the positions
    just before them (overlapping the prefix), so their distance to the request is unchanged.
    The model uses rotary positions, so any integers are valid."""
    n, length = len(prompt.ids), prompt.end - prompt.start
    pos = list(range(n))
    if VPOS["on"] and length:
        pos = list(range(prompt.start)) + [prompt.start - length + j for j in range(length)] \
            + [i - length for i in range(prompt.end, n)]
    return torch.tensor([pos], device=device)
     # running sums for "fraction of the direct contribution fitted"

SITES = {"mlp_down": ["mlp.down_proj"], "mlp": ["mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"],
         "attn": ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj"]}
SITES["all"] = SITES["attn"] + SITES["mlp"]


class Switch:
    on = False


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int, switch: Switch, gen: torch.Generator):
        super().__init__()
        self.base, self.switch = base, switch
        dev = base.weight.device       # the update is kept in float32 whatever the base precision
        self.A = nn.Parameter((torch.randn(rank, base.in_features, generator=gen) / base.in_features ** 0.5).to(dev))
        self.B = nn.Parameter(torch.zeros(base.out_features, rank, device=dev))

    def forward(self, x):
        y = self.base(x)
        return y + ((x.float() @ self.A.T) @ self.B.T).to(y.dtype) if self.switch.on else y


def resolve(root: nn.Module, path: str) -> tuple[nn.Module, str]:
    *parents, leaf = path.split(".")
    for name in parents:
        root = getattr(root, name)
    return root, leaf


@contextmanager
def lora(model, sites: list[str], rank: int, switch: Switch, layers: range | None = None, seed: int = 0):
    """Attach low-rank updates to the named matrices of the chosen blocks; restore on exit."""
    gen = torch.Generator().manual_seed(seed)
    added, params = [], []
    for index, layer in enumerate(decoder_layers(model)):
        if layers is not None and index not in layers:
            continue
        for path in sites:
            parent, leaf = resolve(layer, path)
            base = getattr(parent, leaf)
            wrapped = LoRALinear(base, rank, switch, gen)
            setattr(parent, leaf, wrapped)
            added.append((parent, leaf, base))
            params += [wrapped.A, wrapped.B]
    try:
        yield params
    finally:
        for parent, leaf, base in added:
            setattr(parent, leaf, base)


@torch.no_grad()
def instructed_pass(model, prompt: Prompt, need_logits: bool = True):
    """One pass with the instructions visible. Returns logits and, per block, the call
    arguments and the block output."""
    device = next(model.parameters()).device
    ids = torch.tensor([prompt.ids], device=device)
    calls, outs, handles = {}, {}, []
    for i, layer in enumerate(decoder_layers(model)):
        handles.append(layer.register_forward_pre_hook(
            lambda mod, args, kwargs, i=i: calls.__setitem__(i, (args, kwargs)), with_kwargs=True))
        handles.append(layer.register_forward_hook(lambda mod, args, out, i=i: outs.__setitem__(i, out[0])))
    try:
        pos = position_ids(prompt, device)
        if need_logits:
            logits = model(input_ids=ids, attention_mask=torch.ones_like(ids), position_ids=pos, use_cache=False).logits[0]
        else:                       # skip the vocabulary-sized output layer when only block states are needed
            model.model(input_ids=ids, attention_mask=torch.ones_like(ids), position_ids=pos, use_cache=False)
            logits = None
    finally:
        for h in handles:
            h.remove()
    return logits, calls, outs


def kept(prompt: Prompt, device) -> torch.Tensor:
    return torch.tensor(list(range(prompt.start)) + list(range(prompt.end, len(prompt.ids))), device=device)


def clip(opt) -> None:
    torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g["params"]], 1.0)


def own_input_step(model, prompt: Prompt, switch: Switch, opt) -> float:
    """Per-block regression onto the instructed block outputs, but from the block inputs of
    the model run WITHOUT the instructions and with the current updates active. Two forward
    passes, still no backward pass through the depth of the model. Diagnostic: it removes
    the instruction's trace from the inputs each block is trained on."""
    device = next(model.parameters()).device
    _, _, outs = instructed_pass(model, prompt, need_logits=False)
    keep = kept(prompt, device)
    bare = Prompt(prompt.without_instruction(), prompt.start, prompt.start, 0)
    switch.on = True
    total = 0.0
    try:
        _, calls, _ = instructed_pass(model, bare, need_logits=False)       # same capture, no instruction in the sequence
        opt.zero_grad(set_to_none=True)
        for i, layer in enumerate(decoder_layers(model)):
            args, kwargs = calls[i]
            pred = layer(*args, **kwargs)[0]
            target = outs[i][0, keep].float()
            loss = (pred[0].float() - target).pow(2).sum(-1).mean() / target.pow(2).sum(-1).mean()
            loss.backward()
            total += loss.item()
        clip(opt)
        opt.step()
    finally:
        switch.on = False
    return total


def replay(layer, args, kwargs, keep: torch.Tensor, x: torch.Tensor | None = None) -> torch.Tensor:
    """Run one block on the kept (non-instruction) positions only and return (1, len(keep), H).

    With the instruction hidden, a kept position can only attend to other kept positions, so
    the instruction tokens can be dropped from the sequence: the result equals the full
    replay with a mask, at a cost that does not grow with the length of the instructions.
    Positions keep their original rotary embeddings."""
    h = (args[0] if x is None else x)[:, keep]
    n = keep.numel()
    kw = dict(kwargs)
    kw["attention_mask"] = torch.full((n, n), torch.finfo(h.dtype).min, dtype=h.dtype, device=h.device).triu(1)[None, None]
    if kw.get("position_embeddings") is not None:
        kw["position_embeddings"] = tuple(e[:, keep] for e in kw["position_embeddings"])
    if kw.get("position_ids") is not None:
        kw["position_ids"] = kw["position_ids"][:, keep]
    if kw.get("cache_position") is not None:
        # Gemma-2 uses this only to place its sliding attention window; the replayed sub-sequence is
        # short, so count from zero (the original indices broke the window slice past 4096 tokens).
        kw["cache_position"] = torch.arange(n, device=h.device)
    return layer(h, *args[1:], **kw)[0]


def head_logits(model, ids: torch.Tensor, positions: slice) -> torch.Tensor:
    """Logits at the given positions only, skipping the output layer elsewhere when the model
    has no extra processing after it."""
    if getattr(model.config, "final_logit_softcapping", None) is None and hasattr(model, "lm_head"):
        hidden = model.model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False).last_hidden_state
        return model.lm_head(hidden[0, positions])
    return model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False).logits[0, positions]


@torch.no_grad()
def accumulated_trace(model, calls, outs, block) -> list[torch.Tensor]:
    """For each block, the sum of the instruction's direct contributions written by earlier
    blocks: sum over l' < l of (instructed block output - the same block on the same input
    with the instruction hidden). Subtracting it from the instructed block input gives a
    first-order estimate of the uninstructed block input without running that model."""
    acc, deltas, total = [], [], None
    keep = (~block.any(0)).nonzero().squeeze(-1)          # every position that is not an instruction token
    for i, layer in enumerate(decoder_layers(model)):
        args, kwargs = calls[i]
        acc.append(torch.zeros_like(args[0]) if total is None else total.clone())
        delta = torch.zeros_like(outs[i])                 # zero at instruction positions, as with the full masked replay
        delta[:, keep] = outs[i][:, keep] - replay(layer, args, kwargs, keep)
        deltas.append(delta)
        total = delta if total is None else total + delta
    return acc, deltas


def sensitivities(model, prompt: Prompt) -> list[torch.Tensor]:
    """Gradient of the served response's log-likelihood with respect to every block output,
    from one ordinary backward pass through the instructed pass. Scaled to unit RMS per block."""
    device = next(model.parameters()).device
    ids = torch.tensor([prompt.ids], device=device)
    held, handles = {}, []
    for i, layer in enumerate(decoder_layers(model)):
        def keep_grad(mod, args, out, i=i):
            out[0].retain_grad()
            held[i] = out[0]
        handles.append(layer.register_forward_hook(keep_grad))
    try:
        with torch.enable_grad():
            emb = model.get_input_embeddings()(ids).detach().requires_grad_(True)
            logits = model(inputs_embeds=emb, attention_mask=torch.ones_like(ids),
                           position_ids=position_ids(prompt, device), use_cache=False).logits[0]
            nll = torch.nn.functional.cross_entropy(logits[prompt.resp - 1:-1].float(), ids[0, prompt.resp:], reduction="sum")
            nll.backward()
    finally:
        for h in handles:
            h.remove()
    out = []
    for i in range(len(held)):
        g = held[i].grad[0].detach()
        out.append(g / g.pow(2).mean().sqrt().clamp_min(1e-20))
    return out


def local_step(model, prompt: Prompt, switch: Switch, opt, inputs: str = "instructed", cal=None,
               sens: bool = False, opts: frozenset = frozenset()) -> float:
    """Per-block regression onto the instructed block outputs, instruction tokens hidden.

    `inputs` chooses what each block is given, all from the single instructed pass:
      instructed  the instructed model's block input as is
      clean       that input minus the accumulated direct trace (estimated uninstructed input)
      mix         that input minus a random fraction (uniform in [0, 1]) of the trace
      noise       that input plus random noise of half the trace's norm (control)
      cal         that input minus a calibrated linear estimate of (instructed - uninstructed) input
      calmix      the same, scaled by a random fraction
    `sens` weights each block's error by the output's sensitivity to it (one backward pass).
    `opts`: posw (weight each position by the size of the instruction's direct contribution there),
    reqonly / responly (train on request or response positions only), perblock (draw the mixing
    fraction per block), skew (draw it as sqrt(u), favouring full subtraction), early (subtract
    only in the first third of the blocks).
    """
    device = next(model.parameters()).device
    weights = sensitivities(model, prompt) if sens else None
    _, calls, outs = instructed_pass(model, prompt, need_logits=False)
    block = block_matrix(len(prompt.ids), prompt.start, prompt.end, device)
    keep = kept(prompt, device)
    every = keep                                           # all non-instruction positions; `keep` may be narrowed for the loss
    acc, deltas = accumulated_trace(model, calls, outs, block)
    def draw() -> float:
        u = random.random()
        return {"clean": 1.0, "cal": 1.0}.get(inputs, u ** 0.5 if "skew" in opts else u)

    alpha = draw()
    instructed = prompt.end > prompt.start
    n_blocks = len(decoder_layers(model))
    if "reqonly" in opts and instructed:
        keep = keep[(keep >= prompt.end) & (keep < prompt.resp)]
    elif "responly" in opts and instructed:
        keep = keep[keep >= prompt.resp]
    switch.on = True
    total = 0.0
    try:
        opt.zero_grad(set_to_none=True)
        for i, layer in enumerate(decoder_layers(model)):
            args, kwargs = calls[i]
            if "perblock" in opts:
                alpha = draw()
            if "early" in opts and i >= n_blocks // 3:
                pass
            elif inputs in ("clean", "mix"):
                args = (args[0] - alpha * acc[i], *args[1:])
            elif inputs in ("cal", "calmix") and instructed:
                W, b = cal[i]
                args = (args[0] - alpha * (args[0] @ W.T + b), *args[1:])
            elif inputs == "noise":
                eps = torch.randn_like(args[0])
                eps = eps / eps.norm(dim=-1, keepdim=True) * acc[i].norm(dim=-1, keepdim=True) * 0.5
                args = (args[0] + eps, *args[1:])
            pred = replay(layer, args, kwargs, every)
            if not pred.requires_grad:            # block outside the updated layer range
                continue
            chosen = pred[0] if keep.numel() == every.numel() else pred[0, torch.isin(every, keep)]
            target = outs[i][0, keep].float()
            sq = (chosen.float() - target).pow(2).sum(-1)
            err = sq.mean()
            if "posw" in opts and instructed:
                size = deltas[i][0, keep].float().pow(2).sum(-1)
                w = 0.1 + size / size.mean().clamp_min(1e-20)
                loss = (w * sq).sum() / w.sum() / target.pow(2).sum(-1).mean()
            else:
                loss = err / target.pow(2).sum(-1).mean()
            if sens:
                weighted = (weights[i][keep].float() * (chosen.float() - target)).pow(2).sum(-1).mean()
                loss = weighted / target.pow(2).sum(-1).mean() + 0.1 * loss
            if keep.numel() == 0:
                continue
            loss.backward()
            total += loss.item()
            FIT["err"] += err.item()
            FIT["base"] += deltas[i][0, keep].float().pow(2).sum(-1).mean().item()
        clip(opt)
        opt.step()
    finally:
        switch.on = False
    return total

def global_step(model, prompt: Prompt, switch: Switch, opt) -> float:
    """Two-pass reference: KL to the instructed distribution, backprop through the plain model."""
    device = next(model.parameters()).device
    ids = torch.tensor([prompt.ids], device=device)
    first = prompt.resp - 1 - prompt.end
    with torch.no_grad():
        teacher = head_logits(model, ids, slice(prompt.end, None))
    bare = torch.tensor([prompt.without_instruction()], device=device)
    switch.on = True
    try:
        student = model(input_ids=bare, attention_mask=torch.ones_like(bare), use_cache=False).logits[0, prompt.start:]
        t = teacher[first:-1].float().log_softmax(-1)
        s = student[first:-1].float().log_softmax(-1)
        loss = (t.exp() * (t - s)).sum(-1).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        clip(opt)
        opt.step()
    finally:
        switch.on = False
    return loss.item()
