"""Online context distillation inside the engine: recording and the per-block adapter update.

Installed as vllm/ocd.py by apply.py. Configuration by environment for now:
  OCD_PRE, OCD_CTX   tokens [PRE, PRE+CTX) of a request are the standing context (PRE+CTX on a page boundary)
  OCD_LEARN=1        record and learn from start-up
  OCD_LAYERS         the adapter covers the first K layers (default 20)
  OCD_RANK           adapter rank (default 256)
  OCD_C              damping of the update, in units of hidden size x mean feature variance (default 10)
  OCD_CAP            rows held before an update (default 1024); OCD_BLK rows per update (default 256)
  OCD_DUMP           control path: a JSON file <path>.cmd is executed between two steps, the reply goes to <path>.done

Per attention layer the backend calls `record` right after its kernel call. For every query row it
gets the attention output without the context keys from two more calls to the same kernel (pages after
the context; the tokens before it), merged by their softmax normalisers, and writes that feature and
the difference to the normal output into fixed buffers. Everything in `record` is tensor arithmetic on
persistent buffers, so it is captured in the engine's CUDA graph for decode batches. `prepare` runs on
the host once per step (from the metadata builder), assigns buffer rows, and when the buffer is full
applies the update to the adapter.

The only state per context is the adapter: per layer a hidden x rank matrix A (plus an intercept row)
and the hidden x rank output directions Q, fixed from the first full buffer. One update on a block of
rows Z (features) and T (targets): A += Z' (Z Z' + c I)^-1 (T Q - Z A), a rows x rows solve. There are
no running sums, no final solve and no export step: `merge` adds A Q' to the output projections in
place, after which the engine serves the plain model, and the captured graphs are dropped so that they
are captured again without the recording operations.
"""
from __future__ import annotations

import json
import os
import re
import time

import torch

PRE = int(os.environ.get("OCD_PRE", "0"))
CTX = int(os.environ.get("OCD_CTX", "0"))
END = PRE + CTX
ENABLED = CTX > 0
LEARN = os.environ.get("OCD_LEARN", "0") == "1"
LAYERS = int(os.environ.get("OCD_LAYERS", "20"))
RANK = int(os.environ.get("OCD_RANK", "256"))
DAMP = float(os.environ.get("OCD_C", "10"))
CAP = int(os.environ.get("OCD_CAP", "1024"))
BLK = int(os.environ.get("OCD_BLK", "256"))
DUMP = os.environ.get("OCD_DUMP")
RESP_W = float(os.environ.get("OCD_RESP_W", "1.0"))      # weight of a decoded token's row relative to a request token's

S = None      # state, created by init()
MODEL = None
WRAPPERS = []


class State:
    def __init__(self, layer_names, hidden, device, max_tokens, max_pages):
        L = len(layer_names)
        self.index = {n: int(re.search(r"layers\.(\d+)\.", n).group(1)) for n in layer_names}      # by depth
        k = min(LAYERS, L)
        self.buf = {l: l for l in range(k)}                    # layer -> buffer index; the last layer is recorded for its
        self.buf.setdefault(L - 1, k)                          # feature variance only (the unit of the damping)
        self.k, self.var_buf, nb = k, self.buf[L - 1], len(self.buf)
        self.hidden, self.device, self.max_tokens = hidden, device, max_tokens
        self.Z = torch.zeros(nb, CAP + 1, hidden, dtype=torch.float16, device=device)      # row CAP is scratch
        self.D = torch.zeros(nb, CAP + 1, hidden, dtype=torch.float16, device=device)
        self.W = torch.zeros(CAP + 1, dtype=torch.float32, device=device)
        self.slot = torch.full((max_tokens,), CAP, dtype=torch.int64, device=device)
        self.kind = torch.zeros(max_tokens, dtype=torch.float32, device=device)           # 0 skip, 1 request token, 2 decoded token
        self.pages = torch.arange(max_pages, dtype=torch.int64, device=device)
        self.ptr = 0
        self.sel = None
        self.A = torch.zeros(k, hidden + 1, RANK, device=device)                           # the learning state
        self.Q = None                                                                      # k x hidden x RANK, output directions
        self.P = None                                                                      # W_O' Q: feature-space target -> coordinates
        self.var, self.nvar = 0.0, 0
        self.rows = self.updates = self.dropped = self.empty = 0
        self.t_update = self.t_warm = 0.0
        self.rec = LEARN                                       # whether `record` puts its operations into captured graphs
        self.merged = False


def init(layer_names, hidden, device, max_tokens, max_pages) -> None:
    global S
    if ENABLED and S is None:
        S = State(list(layer_names), hidden, device, max_tokens, max_pages)


def projections():
    return [MODEL.model.layers[l].self_attn.o_proj for l in range(S.k if S is not None else LAYERS)]


RUNNER = None


def tick(runner) -> None:
    """Start of an engine step, before its inputs are prepared: execute a pending control command."""
    global RUNNER
    RUNNER = runner
    if S is None or not DUMP or not os.path.exists(DUMP + ".cmd"):
        return
    spec = json.load(open(DUMP + ".cmd"))
    os.remove(DUMP + ".cmd")
    out = command(spec)
    with open(DUMP + ".done.tmp", "w") as f:
        json.dump(out, f)
    os.replace(DUMP + ".done.tmp", DUMP + ".done")


def attach(model) -> None:
    """Called by the model runner when the weights are loaded, before anything is compiled or captured.
    The adapted projections get a zero bias, so that the intercept can be merged in place later."""
    global MODEL
    MODEL = model
    if not ENABLED:
        return
    from vllm.compilation.cuda_graph import CUDAGraphWrapper      # keep track of the graph holders (the engine freezes the
    if not getattr(CUDAGraphWrapper, "_ocd", False):               # garbage collector after start-up, so they cannot be found later)
        orig = CUDAGraphWrapper.__init__

        def patched_init(self, *a, **k):
            orig(self, *a, **k)
            WRAPPERS.append(self)
        CUDAGraphWrapper.__init__ = patched_init
        CUDAGraphWrapper._ocd = True
    for layer in list(model.model.layers)[:LAYERS]:
        pr = layer.self_attn.o_proj
        if pr.bias is None:
            pr.bias = torch.nn.Parameter(torch.zeros(pr.weight.shape[0], dtype=pr.weight.dtype, device=pr.weight.device),
                                         requires_grad=False)


def reset_graphs() -> float:
    """Drop the captured graphs and capture them again (with or without the recording operations,
    as `S.rec` says), the way the engine does at start-up. Returns the seconds it took."""
    t0 = time.perf_counter()
    old = list(RUNNER.cudagraph_manager.graphs.values())       # kept alive until the new ones exist: the graph memory
    RUNNER.cudagraph_manager.release_graphs()                  # pool must not become unused in between
    for o in WRAPPERS:
        for e in o.concrete_cudagraph_entries.values():
            old.append(e.cudagraph)
            e.cudagraph = None
    ptr = S.ptr
    RUNNER.capture_model()
    del old
    S.ptr = ptr                                                # the capture's dummy batches do not count as rows
    torch.cuda.synchronize()
    return time.perf_counter() - t0


def update(Z: torch.Tensor, D: torch.Tensor, w: torch.Tensor) -> None:
    """One step on a block: Z, D are layers x rows x hidden (feature; target before the output projection)."""
    s0 = S.var ** 0.5
    Za = torch.cat([Z, torch.full_like(Z[..., :1], s0)], -1)
    R = (D @ S.P - Za @ S.A) * w.sqrt()[None, :, None]
    Za = Za * w.sqrt()[None, :, None]
    K = (Za @ Za.transpose(1, 2)).double()
    K.diagonal(dim1=1, dim2=2).add_(DAMP * S.hidden * S.var)
    S.A += Za.transpose(1, 2) @ torch.linalg.solve(K, R.double()).float()
    S.updates += 1


def flush() -> None:
    n = S.ptr
    if n == 0:
        return
    t0 = time.perf_counter()
    w = S.W[:n]
    w = torch.where(w == 2, torch.full_like(w, RESP_W), w)
    S.empty += int((S.Z[0, :n].float().abs().sum(1) == 0).sum())      # rows that were given a slot but never written
    S.nvar += 1
    S.var += (S.Z[S.var_buf, :n].float().var(0).mean().item() - S.var) / S.nvar
    if S.Q is None:
        if n < RANK:                                           # too few rows to fix the output directions: wait for more
            S.dropped += n
            S.ptr = 0
            S.W.zero_()
            return
        Q, P = [], []
        for l, pr in enumerate(projections()):
            Wo = pr.weight.float()                             # out x in
            T = S.D[l, :n].float() @ Wo.T
            q = torch.linalg.svd(T, full_matrices=False)[2][:RANK].T.contiguous()
            Q.append(q)
            P.append(Wo.T @ q)
        S.Q, S.P = torch.stack(Q), torch.stack(P)
        torch.cuda.synchronize()
        S.t_warm = time.perf_counter() - t0
        t0 = time.perf_counter()
    for a in range(0, n, BLK):
        b = min(a + BLK, n)
        update(S.Z[: S.k, a:b].float(), S.D[: S.k, a:b].float(), w[a:b])
    torch.cuda.synchronize()
    S.t_update += time.perf_counter() - t0
    S.rows += n
    S.ptr = 0
    S.W.zero_()
    S.Z[0, :n].zero_()


def merge() -> dict:
    """Add the adapter to the output projections in place and stop recording."""
    global LEARN
    flush()
    t0 = time.perf_counter()
    s0 = S.var ** 0.5
    if S.Q is not None and not S.merged:
        for l, pr in enumerate(projections()):
            pr.weight.data += (S.Q[l] @ S.A[l, :-1].T).to(pr.weight.dtype)          # out x in
            pr.bias.data += (s0 * S.A[l, -1] @ S.Q[l].T).to(pr.bias.dtype)
        S.merged = True
    LEARN, S.rec = False, False
    torch.cuda.synchronize()
    t1 = time.perf_counter()
    return {"merged": S.merged, "merge_s": t1 - t0, "recapture_s": reset_graphs()}


def export(dest: str) -> dict:
    """The same adapter as a PEFT LoRA (without the intercept), for serving several contexts on one model."""
    from safetensors.torch import save_file
    t0 = time.perf_counter()
    tensors = {}
    for l in range(S.k):
        key = f"base_model.model.model.layers.{l}.self_attn.o_proj"
        tensors[key + ".lora_A.weight"] = S.A[l, :-1].T.contiguous().cpu()
        tensors[key + ".lora_B.weight"] = S.Q[l].contiguous().cpu()
    os.makedirs(dest, exist_ok=True)
    save_file(tensors, os.path.join(dest, "adapter_model.safetensors"))
    with open(os.path.join(dest, "adapter_config.json"), "w") as f:
        json.dump({"peft_type": "LORA", "task_type": "CAUSAL_LM", "r": RANK, "lora_alpha": RANK, "target_modules": ["o_proj"],
                   "lora_dropout": 0.0, "bias": "none", "inference_mode": True}, f)
    return {"export_s": time.perf_counter() - t0}


def stats() -> dict:
    return {"rows": S.rows, "pending": S.ptr, "updates": S.updates, "dropped": S.dropped, "empty": S.empty, "wrappers": len(WRAPPERS), "update_s": S.t_update, "warm_s": S.t_warm,
            "var": S.var, "learn": LEARN, "rec": S.rec, "merged": S.merged, "layers": S.k, "rank": RANK,
            "state_bytes": S.A.numel() * 4 + (S.Q.numel() * 4 if S.Q is not None else S.k * S.hidden * RANK * 4),
            "buffer_bytes": (S.Z.numel() + S.D.numel()) * 2}


def command(spec: dict) -> dict:
    global LEARN
    op, out = spec["op"], {}
    if op == "learn":                                          # start (or stop) recording; graphs are captured again
        LEARN = bool(spec.get("on", True))
        if S.rec != LEARN:
            S.rec = LEARN
            out["recapture_s"] = reset_graphs()
    elif op == "flush":
        flush()
    elif op == "merge":
        out = merge()
    elif op == "export":
        flush()
        out = export(spec["dest"])
    return {**out, **stats()}


def prepare(common) -> None:
    """Host side, once per step: give each query row of this step a buffer row (or the scratch row)."""
    if S is None:
        return
    n = common.num_actual_tokens
    S.sel = None
    if not LEARN or n > S.max_tokens:
        S.slot[:n] = CAP
        S.kind[:n] = 0
        return
    start = common.query_start_loc_cpu[: common.num_reqs + 1]
    lens = common.seq_lens_cpu_upper_bound
    lens = (common.seq_lens.cpu() if lens is None else lens)[: common.num_reqs]
    counts = start[1:] - start[:-1]
    seq = torch.repeat_interleave(torch.arange(common.num_reqs), counts)
    m = min(n, seq.numel())                                                   # a batch may be padded to a captured graph size
    seq = seq[:m]
    pos = lens[seq] - counts[seq] + (torch.arange(m) - start[seq])            # absolute position of each query row
    kind = torch.where(pos >= END, torch.where(counts[seq] == 1, 2.0, 1.0), 0.0)
    k = int((kind > 0).sum())
    if k > CAP:
        kind.zero_(); k = 0
    if S.ptr + k > CAP:
        flush()
    slot = torch.full((n,), CAP, dtype=torch.int64)
    slot[:m][kind > 0] = S.ptr + torch.arange(k)
    S.ptr += k
    S.slot[:n].copy_(slot)
    S.kind[:n] = 0
    S.kind[:m].copy_(kind)
    if int(counts.max()) > 1:
        # A batch with prompt tokens runs outside the captured graph. The extra kernel calls then get only
        # the rows that are recorded (a sequence must not bring more query rows than it has keys left).
        rows = (kind > 0).nonzero().flatten()
        seqs, per = torch.unique_consecutive(seq[rows], return_counts=True)
        S.sel = (rows.to(S.device), seqs.to(S.device),
                 torch.cat([torch.zeros(1, dtype=torch.int64), per.cumsum(0)]).to(S.device, torch.int32), int(per.max()) if per.numel() else 0)


def record(impl, layer, query, key_cache, value_cache, output, meta) -> None:
    if S is None or not S.rec:
        return
    l = S.buf.get(S.index[layer.layer_name])                  # layers outside the adapter are not recorded
    if l is None:
        return
    from vllm.vllm_flash_attn import flash_attn_varlen_func
    n = query.shape[0]
    cu, lens, table = meta.query_start_loc, meta.seq_lens, meta.block_table
    block = key_cache.shape[1]
    if meta.max_query_len > 1:                    # eager path
        if S.sel is None or S.sel[0].numel() == 0:
            return
        rows, seqs, cu_s, nq = S.sel
        kw = dict(q=query[rows], k=key_cache, v=value_cache, cu_seqlens_q=cu_s, max_seqlen_q=nq, softmax_scale=impl.scale,
                  return_softmax_lse=True, fa_version=impl.vllm_flash_attn_version)
        used = (lens[seqs] - END).to(torch.int32)
        o_own, l_own = flash_attn_varlen_func(seqused_k=used, max_seqlen_k=int(used.max()), causal=True,
                                              block_table=table[seqs][:, END // block:].contiguous(), **kw)
        if PRE:
            o_pre, l_pre = flash_attn_varlen_func(seqused_k=torch.full_like(used, PRE), max_seqlen_k=PRE, causal=False,
                                                  block_table=table[seqs][:, :1].contiguous(), **kw)
            w = torch.softmax(torch.stack([l_own, l_pre]).float(), 0).permute(0, 2, 1)[..., None]
            rest = (w[0] * o_own.float() + w[1] * o_pre.float()).to(output.dtype)
        else:
            rest = o_own
        slot = S.slot[:n][rows]
        S.Z[l].index_copy_(0, slot, rest.flatten(1))
        S.D[l].index_copy_(0, slot, (output[rows] - rest).flatten(1))
        if l == 0:
            S.W.index_copy_(0, slot, S.kind[:n][rows])
        return
    learn = lens > END                                                       # requests that carry the context
    idx = (S.pages[None, : table.shape[1]] + learn[:, None] * (END // block)).clamp(max=table.shape[1] - 1)
    used = torch.where(learn, lens - END, torch.ones_like(lens)).to(torch.int32)
    kw = dict(q=query, k=key_cache, v=value_cache, cu_seqlens_q=cu, max_seqlen_q=meta.max_query_len,
              softmax_scale=impl.scale, return_softmax_lse=True, fa_version=impl.vllm_flash_attn_version)
    o_own, l_own = flash_attn_varlen_func(seqused_k=used, max_seqlen_k=meta.max_seq_len, causal=True,
                                          block_table=table.gather(1, idx) * learn[:, None], **kw)   # other rows (and padding) read page 0
    if PRE:
        o_pre, l_pre = flash_attn_varlen_func(seqused_k=torch.full_like(used, PRE), max_seqlen_k=PRE, causal=False,
                                              block_table=table[:, :1] * learn[:, None], **kw)
        w = torch.softmax(torch.stack([l_own, l_pre]).float(), 0).permute(0, 2, 1)[..., None]     # normalisers are [heads, rows]
        rest = (w[0] * o_own.float() + w[1] * o_pre.float()).to(output.dtype)
    else:
        rest = o_own
    slot = S.slot[:n]
    S.Z[l].index_copy_(0, slot, rest.flatten(1))
    S.D[l].index_copy_(0, slot, (output - rest).flatten(1))
    if l == 0:
        S.W.index_copy_(0, slot, S.kind[:n])
