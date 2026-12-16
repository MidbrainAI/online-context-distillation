# Results by figure and table

[Paper](../../paper/paper.pdf) · [Reproduction instructions](../../README.md) · [Run configurations](../runs.json) · [Input fixtures](../data/)

Each link below opens the recorded measurements. The parent directory name is the key in `runs.json`. To repeat a run, pass that key to [rerun.py](../rerun.py). Where there are two shards, combine the files before averaging. A JSONL file contains one JSON object per line.

## Results reported in the text

Of the 58 run directories, 51 supply data for a table or figure. The other seven support the following comparisons in the [paper](../../paper/paper.pdf). The separate [vLLM fitting summary](engine_fitting.json) for §4.3 is outside this count.

| Passage | Result | Measurements |
| --- | --- | --- |
| §4.1 (p. 8), A.3 (p. 19) | Direct classification updates: 80.9% at 50 requests, 81.6% at the end versus 81.9% in context. | [prox4-mistral](cd-prox4-mistral-20261207-032544/online.s0.jsonl) |
| §4.2 (p. 11) | Switch checks excluded from fitting: 44.4% accuracy after the switch at request 70. | [demo-strict-gsm8k-mistral](cd-demo-strict-gsm8k-mistral-20261206-103811/demo.jsonl) |
| §4.2 (p. 11) | Offline Attention-Patching and LoRA: 410 and 194 GPU seconds, 47% and 39% accuracy. | [offline-gsm8klong-mistral](cd-offline-gsm8klong-mistral-20261208-191409/bench.s0.jsonl) |
| §4.1 (p. 10), A.3 (p. 19) | GSM8K: 26–38% with direct updates versus 42% after truncating a dense fit. | [proxgen-gsm8klong-mistral](cd-proxgen-gsm8klong-mistral-20261208-103023/bench.s0.jsonl) |
| A.3 (p. 19) | GSM8K: 53.3% with all layers versus 68.7% with the last 27. | [gsm8kraw-qwen-layers](cd-gsm8kraw-qwen-layers-20261205-015426/bench.s0.jsonl) |
| A.3 (p. 19) | Written instructions: ROUGE-L 43.7 versus 40.3 with the last 27 layers. | [sni-qwen-layers](cd-sni-qwen-layers-20261205-012831/bench.s0.jsonl) |
| A.4 (p. 20) | Generated questions: masking-only F1 of 0.296 at 100 requests and 0.261 at the end. | [squadsynth-gemma](cd-squadsynth-gemma-20261204-145057/bench.s0.jsonl) |

## Figure and table pages

Figures 1–5 appear on pages 5, 9, 10, 11 and 12. Tables 1–4 appear on pages 6, 10, 11 and 12. Table 5 is on page 19, Tables 6–7 on page 20, Tables 8–9 on page 21 and Tables 10–12 on page 22.

The **Paper** column below gives the location for each run. Several runs can contribute to one number, for example when the tasks or documents were split across runs. Only the complete classification draws enter Figure 2. Mistral draw 43 contributes to Table 5 alone.

## RQ1 · Quality

Figure 1 illustrates the [serving algorithm](../../paper/figures/online-serving.svg). Table 1 lists the [classification tasks and label mappings](../build_ap_tasks.py). For the classification rows below, `unit` identifies the task or mixture and `requests_seen` identifies a checkpoint. Use the last checkpoint per task and method for end-of-stream scores. `in_context` and `held_out` identify tasks with and without demonstrations in the mixed document.

### Tables 2 and 5, Figure 2 · Classification

[run_online_cd.py](../run_online_cd.py) · Use draw 42 for single-task scores in Table 2. Average the mixed-task scores over complete draws (42 and 43 for Gemma and Qwen, 42 for Mistral). The `a` and `b` runs cover complementary sets of six tasks.

| Model | Run | Paper | Measurements |
| --- | --- | --- | --- |
| Gemma | [final-gemma-s42](cd-final-gemma-s42-20261202-013821/) | Figure 2; Tables 2, 5 | [online.s0.jsonl](cd-final-gemma-s42-20261202-013821/online.s0.jsonl) · [online.s1.jsonl](cd-final-gemma-s42-20261202-013821/online.s1.jsonl) |
| Gemma | [final-gemma-s43](cd-final-gemma-s43-20261202-130229/) | Figure 2; Tables 2, 5 | [online.s0.jsonl](cd-final-gemma-s43-20261202-130229/online.s0.jsonl) · [online.s1.jsonl](cd-final-gemma-s43-20261202-130229/online.s1.jsonl) |
| Mistral | [final-mistral-a-s43](cd-final-mistral-a-s43-20261203-085901/) | Table 5 | [online.s0.jsonl](cd-final-mistral-a-s43-20261203-085901/online.s0.jsonl) |
| Mistral | [final-mistral-b-s43](cd-final-mistral-b-s43-20261204-212126/) | Table 5 | [online.s0.jsonl](cd-final-mistral-b-s43-20261204-212126/online.s0.jsonl) |
| Qwen | [final-qwen-s43](cd-final-qwen-s43-20261203-085854/) | Figure 2; Tables 2, 5 | [online.s0.jsonl](cd-final-qwen-s43-20261203-085854/online.s0.jsonl) · [online.s1.jsonl](cd-final-qwen-s43-20261203-085854/online.s1.jsonl) |
| Qwen | [final2-qwen-a-s42](cd-final2-qwen-a-s42-20261202-074935/) | Figure 2; Tables 2, 5 | [online.s0.jsonl](cd-final2-qwen-a-s42-20261202-074935/online.s0.jsonl) |
| Qwen | [final2-qwen-b-s42](cd-final2-qwen-b-s42-20261202-093157/) | Figure 2; Tables 2, 5 | [online.s0.jsonl](cd-final2-qwen-b-s42-20261202-093157/online.s0.jsonl) |
| Mistral | [final3-mistral-a-s42](cd-final3-mistral-a-s42-20261202-130730/) | Figure 2; Tables 2, 5 | [online.s0.jsonl](cd-final3-mistral-a-s42-20261202-130730/online.s0.jsonl) |
| Mistral | [final3-mistral-b-s42](cd-final3-mistral-b-s42-20261202-152740/) | Figure 2; Tables 2, 5 | [online.s0.jsonl](cd-final3-mistral-b-s42-20261202-152740/online.s0.jsonl) |

### Table 2 · Matched offline methods

[run_ap_cd.py](../run_ap_cd.py) · `ap-teacher (full strength)` is Attention-Patching, `local/all` is block replay and `global/all` is end-to-end LoRA. Combine runs 0 and 1 for each model.

| Model | Run | Paper | Measurements |
| --- | --- | --- | --- |
| Gemma | [samestream-gemma-0](cd-samestream-gemma-0-20261204-224614/) | Table 2 | [ap.s0.jsonl](cd-samestream-gemma-0-20261204-224614/ap.s0.jsonl) |
| Gemma | [samestream-gemma-1](cd-samestream-gemma-1-20261204-224620/) | Table 2 | [ap.s1.jsonl](cd-samestream-gemma-1-20261204-224620/ap.s1.jsonl) |
| Mistral | [samestream-mistral-0](cd-samestream-mistral-0-20261205-032152/) | Table 2 | [ap.s0.jsonl](cd-samestream-mistral-0-20261205-032152/ap.s0.jsonl) |
| Mistral | [samestream-mistral-1](cd-samestream-mistral-1-20261205-032159/) | Table 2 | [ap.s1.jsonl](cd-samestream-mistral-1-20261205-032159/ap.s1.jsonl) |

### Section 4.1 and Appendix A.3 · Direct classification updates

[run_online_cd.py](../run_online_cd.py) · For the 81.6% result, average `buckets.in_context.acc` for `prox/last+q256+own10` at the final TREC, CommonsenseQA and SST-2 checkpoints (550, 525 and 450 requests).

| Model | Run | Paper | Measurements |
| --- | --- | --- | --- |
| Mistral | [prox4-mistral](cd-prox4-mistral-20261207-032544/) | §4.1 (p. 8), A.3 (p. 19) | [online.s0.jsonl](cd-prox4-mistral-20261207-032544/online.s0.jsonl) |

### Figure 2, Tables 6 and 7 · Generation

[run_online_bench.py](../run_online_bench.py) · The first run covers document 0, `u1` covers document 1 and `u23` covers documents 2 and 3. Written instructions use one unit per task. The [learning curves](../../paper/plot_generation_curves.py) use the scores; the [paired bootstrap](../bootstrap_ci.py) uses the `texts.*.json` files.

| Model | Run | Paper | Measurements |
| --- | --- | --- | --- |
| Gemma | [commongen-gemma](cd-commongen-gemma-20261204-140636/) | Figure 2; Tables 6, 7 | [bench.s0.jsonl](cd-commongen-gemma-20261204-140636/bench.s0.jsonl) · [Saved answers](cd-commongen-gemma-20261204-140636/) |
| Gemma | [commongen-gemma-u1](cd-commongen-gemma-u1-20261204-161549/) | Figure 2; Tables 6, 7 | [bench.s0.jsonl](cd-commongen-gemma-u1-20261204-161549/bench.s0.jsonl) · [Saved answers](cd-commongen-gemma-u1-20261204-161549/) |
| Gemma | [commongen-gemma-u23](cd-commongen-gemma-u23-20261205-003504/) | Figure 2; Tables 6, 7 | [bench.s0.jsonl](cd-commongen-gemma-u23-20261205-003504/bench.s0.jsonl) · [Saved answers](cd-commongen-gemma-u23-20261205-003504/) |
| Mistral | [commongen-mistral](cd-commongen-mistral-20261204-145104/) | Figure 2; Tables 6, 7 | [bench.s0.jsonl](cd-commongen-mistral-20261204-145104/bench.s0.jsonl) · [Saved answers](cd-commongen-mistral-20261204-145104/) |
| Mistral | [commongen-mistral-u1](cd-commongen-mistral-u1-20261204-161559/) | Figure 2; Tables 6, 7 | [bench.s0.jsonl](cd-commongen-mistral-u1-20261204-161559/bench.s0.jsonl) · [Saved answers](cd-commongen-mistral-u1-20261204-161559/) |
| Mistral | [commongen-mistral-u23](cd-commongen-mistral-u23-20261205-003511/) | Figure 2; Tables 6, 7 | [bench.s0.jsonl](cd-commongen-mistral-u23-20261205-003511/bench.s0.jsonl) · [Saved answers](cd-commongen-mistral-u23-20261205-003511/) |
| Qwen | [commongen-qwen](cd-commongen-qwen-20261204-170238/) | Figure 2; Tables 6, 7 | [bench.s0.jsonl](cd-commongen-qwen-20261204-170238/bench.s0.jsonl) · [Saved answers](cd-commongen-qwen-20261204-170238/) |
| Qwen | [commongen-qwen-u1](cd-commongen-qwen-u1-20261204-183346/) | Figure 2; Tables 6, 7 | [bench.s0.jsonl](cd-commongen-qwen-u1-20261204-183346/bench.s0.jsonl) · [Saved answers](cd-commongen-qwen-u1-20261204-183346/) |
| Qwen | [commongen-qwen-u23](cd-commongen-qwen-u23-20261205-010724/) | Figure 2; Tables 6, 7 | [bench.s0.jsonl](cd-commongen-qwen-u23-20261205-010724/bench.s0.jsonl) · [Saved answers](cd-commongen-qwen-u23-20261205-010724/) |
| Mistral | [gsm8kraw-mistral](cd-gsm8kraw-mistral-20261204-102553/) | Figure 2; Tables 6, 7 | [bench.s0.jsonl](cd-gsm8kraw-mistral-20261204-102553/bench.s0.jsonl) · [Saved answers](cd-gsm8kraw-mistral-20261204-102553/) |
| Mistral | [gsm8kraw-mistral-u1](cd-gsm8kraw-mistral-u1-20261204-145122/) | Figure 2; Tables 6, 7 | [bench.s0.jsonl](cd-gsm8kraw-mistral-u1-20261204-145122/bench.s0.jsonl) · [Saved answers](cd-gsm8kraw-mistral-u1-20261204-145122/) |
| Mistral | [gsm8kraw-mistral-u23](cd-gsm8kraw-mistral-u23-20261205-010213/) | Figure 2; Tables 6, 7 | [bench.s0.jsonl](cd-gsm8kraw-mistral-u23-20261205-010213/bench.s0.jsonl) · [Saved answers](cd-gsm8kraw-mistral-u23-20261205-010213/) |
| Qwen | [gsm8kraw-qwen](cd-gsm8kraw-qwen-20261204-170233/) | Figure 2; Tables 6, 7 | [bench.s0.jsonl](cd-gsm8kraw-qwen-20261204-170233/bench.s0.jsonl) · [Saved answers](cd-gsm8kraw-qwen-20261204-170233/) |
| Qwen | [gsm8kraw-qwen-u1](cd-gsm8kraw-qwen-u1-20261204-183247/) | Figure 2; Tables 6, 7 | [bench.s0.jsonl](cd-gsm8kraw-qwen-u1-20261204-183247/bench.s0.jsonl) · [Saved answers](cd-gsm8kraw-qwen-u1-20261204-183247/) |
| Qwen | [gsm8kraw-qwen-u23](cd-gsm8kraw-qwen-u23-20261205-011848/) | Figure 2; Tables 6, 7 | [bench.s0.jsonl](cd-gsm8kraw-qwen-u23-20261205-011848/bench.s0.jsonl) · [Saved answers](cd-gsm8kraw-qwen-u23-20261205-011848/) |
| Gemma | [sni-gemma](cd-sni-gemma-20261204-185653/) | Figure 2; Tables 6, 7 | [bench.s0.jsonl](cd-sni-gemma-20261204-185653/bench.s0.jsonl) · [Saved answers](cd-sni-gemma-20261204-185653/) |
| Mistral | [sni-mistral](cd-sni-mistral-20261204-195910/) | Figure 2; Tables 6, 7 | [bench.s0.jsonl](cd-sni-mistral-20261204-195910/bench.s0.jsonl) · [Saved answers](cd-sni-mistral-20261204-195910/) |
| Mistral | [sni-mistral-own10](cd-sni-mistral-own10-20261204-212004/) | Figure 2; Tables 6, 7 | [bench.s0.jsonl](cd-sni-mistral-own10-20261204-212004/bench.s0.jsonl) · [Saved answers](cd-sni-mistral-own10-20261204-212004/) |
| Qwen | [sni-qwen](cd-sni-qwen-20261204-200031/) | Figure 2; Tables 6, 7 | [bench.s0.jsonl](cd-sni-qwen-20261204-200031/bench.s0.jsonl) · [Saved answers](cd-sni-qwen-20261204-200031/) |

### Figure 3 and Table 8 · Rank and layer placement

[run_online_cd.py](../run_online_cd.py) · The [plot script](../../paper/plot_rank_sweep.py) computes mean accuracy and KL across the evaluated tasks.

| Model | Run | Paper | Measurements |
| --- | --- | --- | --- |
| Gemma | [sweep-gemma-s42](cd-sweep-gemma-s42-20261202-221433/) | Figure 3; Table 8 | [online.s0.jsonl](cd-sweep-gemma-s42-20261202-221433/online.s0.jsonl) · [online.s1.jsonl](cd-sweep-gemma-s42-20261202-221433/online.s1.jsonl) |
| Mistral | [sweep-mistral-s42](cd-sweep-mistral-s42-20261203-002618/) | Figure 3; Table 8 | [online.s0.jsonl](cd-sweep-mistral-s42-20261203-002618/online.s0.jsonl) |
| Qwen | [sweep-qwen-s42](cd-sweep-qwen-s42-20261202-221444/) | Figure 3; Table 8 | [online.s0.jsonl](cd-sweep-qwen-s42-20261202-221444/online.s0.jsonl) |

### Appendix A.3 · Generation layer comparisons

[run_online_bench.py](../run_online_bench.py) · Compare all layers with the last 27 layers of Qwen.

| Model | Run | Paper | Measurements |
| --- | --- | --- | --- |
| Qwen | [gsm8kraw-qwen-layers](cd-gsm8kraw-qwen-layers-20261205-015426/) | A.3 (p. 19) | [bench.s0.jsonl](cd-gsm8kraw-qwen-layers-20261205-015426/bench.s0.jsonl) |
| Qwen | [sni-qwen-layers](cd-sni-qwen-layers-20261205-012831/) | A.3 (p. 19) | [bench.s0.jsonl](cd-sni-qwen-layers-20261205-012831/bench.s0.jsonl) |

### Section 4.1 · Rank-256 generation comparison

[run_online_bench.py](../run_online_bench.py) · Compare the three direct-update settings with truncation after a dense fit. All use the first GSM8K long document.

| Model | Run | Paper | Measurements |
| --- | --- | --- | --- |
| Mistral | [proxgen-gsm8klong-mistral](cd-proxgen-gsm8klong-mistral-20261208-103023/) | §4.1 (p. 10), A.3 (p. 19) | [bench.s0.jsonl](cd-proxgen-gsm8klong-mistral-20261208-103023/bench.s0.jsonl) |

### Table 9 and Appendix A.4 · SQuAD

[run_online_bench.py](../run_online_bench.py) · Use `buckets.in_context.gold` and `buckets.other.gold` for the two F1 columns. The synthetic-question run is a separate single-article experiment.

| Model | Run | Paper | Measurements |
| --- | --- | --- | --- |
| Gemma | [squad-gemma](cd-squad-gemma-20261203-130637/) | Table 9 | [bench.s0.jsonl](cd-squad-gemma-20261203-130637/bench.s0.jsonl) · [bench.s1.jsonl](cd-squad-gemma-20261203-130637/bench.s1.jsonl) |
| Mistral | [squad-mistral](cd-squad-mistral-20261203-151157/) | Table 9 | [bench.s0.jsonl](cd-squad-mistral-20261203-151157/bench.s0.jsonl) |
| Gemma | [squadsynth-gemma](cd-squadsynth-gemma-20261204-145057/) | A.4 (p. 20) | [bench.s0.jsonl](cd-squadsynth-gemma-20261204-145057/bench.s0.jsonl) |

## RQ2 · Lifetime GPU time

### Table 3 and Figure 4 · Paired streams

[demo_switch.py](../demo_switch.py) · Match `keep_prompt` and `ours` by request number `n`. The [plot](../../paper/plot_timed_stream.py) shows the two ridge runs. The `strict` run uses checks only for the switch decision and is separate from Table 3.

| Model | Run | Paper | Measurements |
| --- | --- | --- | --- |
| Mistral | [demo-gsm8k-mistral](cd-demo-gsm8k-mistral-20261205-210743/) | Figure 4; Table 3 | [demo.jsonl](cd-demo-gsm8k-mistral-20261205-210743/demo.jsonl) |
| Qwen | [demo-gsm8k-qwen](cd-demo-gsm8k-qwen-20261205-201905/) | Figure 4; Table 3 | [demo.jsonl](cd-demo-gsm8k-qwen-20261205-201905/demo.jsonl) |
| Mistral | [demo-step-all-r128-mistral](cd-demo-step-all-r128-mistral-20261207-051153/) | Table 3 | [demo.jsonl](cd-demo-step-all-r128-mistral-20261207-051153/demo.jsonl) |
| Mistral | [demo-step-l20-r256-mistral](cd-demo-step-l20-r256-mistral-20261207-051201/) | Table 3 | [demo.jsonl](cd-demo-step-l20-r256-mistral-20261207-051201/demo.jsonl) |
| Mistral | [demo-strict-gsm8k-mistral](cd-demo-strict-gsm8k-mistral-20261206-103811/) | §4.2 (p. 11) | [demo.jsonl](cd-demo-strict-gsm8k-mistral-20261206-103811/demo.jsonl) |

### Section 4.2 · Offline fitting costs

[run_online_bench.py](../run_online_bench.py) · The first 70 requests supply the fitting examples. `gpu_seconds` includes teacher time.

| Model | Run | Paper | Measurements |
| --- | --- | --- | --- |
| Mistral | [offline-gsm8klong-mistral](cd-offline-gsm8klong-mistral-20261208-191409/) | §4.2 (p. 11) | [bench.s0.jsonl](cd-offline-gsm8klong-mistral-20261208-191409/bench.s0.jsonl) |

### Table 10 · Prefill latency

[bench_serving.py](../bench_serving.py) · Use `ms` for the 64-token query with a 2,048-token document.

| Model | Run | Paper | Measurements |
| --- | --- | --- | --- |
| Gemma | [bench-gemma-f32](cd-bench-gemma-f32-20261203-071002/) | Table 10 | [bench.json](cd-bench-gemma-f32-20261203-071002/bench.json) |
| Mistral | [bench-mistral-f32](cd-bench-mistral-f32-20261203-070252/) | Table 10 | [bench.json](cd-bench-mistral-f32-20261203-070252/bench.json) |
| Qwen | [bench-qwen-f32](cd-bench-qwen-f32-20261203-070244/) | Table 10 | [bench.json](cd-bench-qwen-f32-20261203-070244/bench.json) |

## RQ3 · Concurrent serving

### Table 11 · Adapter quality

[engine_quality.py](../engine_quality.py) · Compare `engine/prompt`, `engine/bare` and `engine/adapter` on the same held-out items.

| Model | Run | Paper | Measurements |
| --- | --- | --- | --- |
| Gemma | [engq-commongen-gemma](cd-engq-commongen-gemma-20261207-035707/) | Table 11 | [engine_quality.json](cd-engq-commongen-gemma-20261207-035707/engine_quality.json) |
| Mistral | [engq-gsm8k-mistral](cd-engq-gsm8k-mistral-20261207-011821/) | Table 11 | [engine_quality.json](cd-engq-gsm8k-mistral-20261207-011821/engine_quality.json) |
| Mistral | [engq-gsm8klong-mistral](cd-engq-gsm8klong-mistral-20261207-035702/) | Table 11 | [engine_quality.json](cd-engq-gsm8klong-mistral-20261207-035702/engine_quality.json) |

### Tables 4 and 12, Figure 5 · Throughput and projections

[bench_vllm.py](../bench_vllm.py) · The `vllm` runs supply cache-disabled throughput. `vllm2` supplies cached, bare and adapter throughput. Use one document for the tables and concurrency 64 at 4K for the [figure](../../paper/plot_engine.py).

| Model | Run | Paper | Measurements |
| --- | --- | --- | --- |
| Mistral | [vllm-mistral](cd-vllm-mistral-20261206-232815/) | Tables 4, 12 | [vllm.json](cd-vllm-mistral-20261206-232815/vllm.json) |
| Mistral | [vllm-mistral-8k](cd-vllm-mistral-8k-20261206-235704/) | Tables 4, 12 | [vllm.json](cd-vllm-mistral-8k-20261206-235704/vllm.json) |
| Mistral | [vllm2-mistral-ctx4k](cd-vllm2-mistral-ctx4k-20261207-011342/) | Figure 5; Tables 4, 12 | [vllm.json](cd-vllm2-mistral-ctx4k-20261207-011342/vllm.json) |
| Mistral | [vllm2-mistral-ctx8k](cd-vllm2-mistral-ctx8k-20261207-021853/) | Tables 4, 12 | [vllm.json](cd-vllm2-mistral-ctx8k-20261207-021853/vllm.json) |

For the separate fitting experiment in §4.3, see the [aggregate measurements](engine_fitting.json), [engine changes](../vllm_fork/ocd.py) and [lifecycle driver](../vllm_fork/lifecycle_step.py). The 62% and 54% cache-hit scenarios are projections; no request traces are included.
