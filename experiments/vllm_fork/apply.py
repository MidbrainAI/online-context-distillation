"""Apply the fork's changes to an installed vLLM 0.34.0:  python apply.py <site-packages>/vllm"""
import shutil
import sys
from pathlib import Path

root, here = Path(sys.argv[1]), Path(__file__).parent
shutil.copy(here / "ocd.py", root / "ocd.py")

EDITS = {
    "v1/attention/backends/flash_attn.py": [
        # after the kernel call of the attention backend
        ("                aux_tensors=rswa_aux or mm_aux,\n            )\n            return output\n",
         "                aux_tensors=rswa_aux or mm_aux,\n            )\n"
         "            from vllm import ocd\n"
         "            if ocd.S is not None:\n"
         "                ocd.record(self, layer, query[:num_actual_tokens], key_cache, value_cache,\n"
         "                           output[:num_actual_tokens], attn_metadata)\n"
         "            return output\n"),
        # buffers are allocated when the metadata builder is created, before any graph is captured
        ("        self.supports_draft_decode_metadata_update = self.dcp_world_size == 1\n",
         "        self.supports_draft_decode_metadata_update = self.dcp_world_size == 1\n"
         "        from vllm import ocd\n"
         "        ocd.init(layer_names, self.num_heads_q * self.headdim, device,\n"
         "                 vllm_config.scheduler_config.max_num_batched_tokens,\n"
         "                 vllm_config.model_config.max_model_len // self.block_size + 2)\n"),
        # once per step on the host
        ("        num_reqs = common_attn_metadata.num_reqs\n        num_actual_tokens = common_attn_metadata.num_actual_tokens\n        max_query_len = common_attn_metadata.max_query_len\n        max_seq_len = common_attn_metadata.max_seq_len\n        if envs.VLLM_BATCH_INVARIANT:",
         "        from vllm import ocd\n        ocd.prepare(common_attn_metadata)\n"
         "        num_reqs = common_attn_metadata.num_reqs\n        num_actual_tokens = common_attn_metadata.num_actual_tokens\n        max_query_len = common_attn_metadata.max_query_len\n        max_seq_len = common_attn_metadata.max_seq_len\n        if envs.VLLM_BATCH_INVARIANT:"),
    ],
}
EDITS["v1/worker/gpu/model_runner.py"] = [
    ("                    model_config=self.vllm_config.model_config,\n                )\n            if self.lora_config:\n",
     "                    model_config=self.vllm_config.model_config,\n                )\n"
     "            from vllm import ocd\n            ocd.attach(self.model)\n"
     "            if self.lora_config:\n"),
]
EDITS["v1/worker/gpu/model_runner.py"].append(
    ("        if not dummy_run:\n            self.draft_tokens_handler.begin_step(scheduler_output)\n",
     "        if not dummy_run:\n            from vllm import ocd\n            ocd.tick(self)\n"
     "            self.draft_tokens_handler.begin_step(scheduler_output)\n"))
for rel, edits in EDITS.items():
    f = root / rel
    orig = f.with_suffix(f.suffix + ".orig")
    if not orig.exists():
        shutil.copy(f, orig)
    s = orig.read_text()
    for old, new in edits:
        assert s.count(old) == 1, (rel, old[:60], s.count(old))
        s = s.replace(old, new)
    f.write_text(s)
    print("patched", rel)
