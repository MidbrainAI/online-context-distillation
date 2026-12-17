<a href="https://www.midbrain.ai/">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/midbrain-dark.svg">
    <img src="assets/midbrain.svg" alt="MidBrain" width="136">
  </picture>
</a>

# Online Context Distillation: Learning from a Single Forward Pass

[![arXiv:2612.26372](https://img.shields.io/badge/arXiv-2612.26372-b31b1b.svg)](https://arxiv.org/abs/2612.26372)
[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB.svg)](pyproject.toml)
[![Code license: MIT](https://img.shields.io/badge/Code_license-MIT-22863a.svg)](LICENSE)

Jesper Derehag · [MidBrain Research](https://www.midbrain.ai/#research) · [MidBrain Memory](https://memory.midbrain.ai/)

[LaTeX source](paper/paper.tex) · [Paper-to-run index](experiments/results/README.md) · [Run configurations](experiments/runs.json)

When many requests share a document, an inference server can learn an adapter while it answers them. We use the attention weights and values from the serving pass to compute how each layer's output would change if the query could no longer attend to the document. We fit the adapter to recover that contribution. After the switch, the server answers new requests without the document.

## Main results

The following results come from three separate experiments.

| Question | Result | Evidence |
| --- | --- | --- |
| RQ1: How much accuracy does the adapter retain? | On TREC, CommonsenseQA and SST-2, Mistral-7B with rank-256 direct updates and sampled document-free passes reached 80.9% after 50 requests and 81.6% at the end of the streams, versus 81.9% with the document. | [Classification checkpoints](experiments/results/cd-prox4-mistral-20261207-032544/online.s0.jsonl) · [Fitting code](experiments/run_online_cd.py) |
| RQ2: When does learning pay for itself? | On the sequential GSM8K stream, Mistral switched after request 70. The rank-256 adapter in the first 20 layers broke even at request 73 and saved 24.4% of GPU time over 250 requests. | [Paired timings](experiments/results/cd-demo-step-l20-r256-mistral-20261207-051201/demo.jsonl) · [Switching code](experiments/demo_switch.py) |
| RQ3: What does fitting cost under load? | At concurrency 16, fitting took 3.8% more GPU time per generated token. The two sets of 70 requests shared a document but contained different queries. | [Aggregate measurements](experiments/results/engine_fitting.json) · [vLLM lifecycle](experiments/vllm_fork/lifecycle_step.py) |

For the full set of runs, use the [results index](experiments/results/README.md). To check a confidence interval, [rescore saved answers](#inspect-the-recorded-results). To repeat an experiment with model weights, [rerun its configuration](#rerun-a-configuration).

## Experiments

The [paper-to-run index](experiments/results/README.md) links each of the 58 run directories to the corresponding figure, table or passage. Of these, 51 contribute to figures or tables and seven support [results reported in the text](experiments/results/README.md#results-reported-in-the-text). A run can cover several methods or just one part of a dataset. The separate vLLM fitting measurements are available only as aggregates.

To go from a run ID back to the paper, look up its `paper` field in [runs.json](experiments/runs.json). The same entry lists the script, model, arguments, GPU count and shard count. The [input fixtures](experiments/data/) contain the evaluation examples; [metrics.py](experiments/metrics.py) defines the generation scores.

| Paper | Run ID prefix or artifact | What to compare |
| --- | --- | --- |
| Figure 1 | [Architecture SVG](paper/figures/online-serving.svg) | Serving pass, masking and accumulated ridge |
| Tables 2, 5; Figure 2 | `cd-final*`, `cd-samestream-*` | Classification draws 42 and 43; matched Attention-Patching and LoRA baselines on draw 42 |
| §4.1 and Appendix A | `cd-prox4-*`, `cd-proxgen-*` | Direct updates on three classification streams and one long GSM8K stream |
| Figure 2; Tables 6–7 | `cd-gsm8kraw-*`, `cd-commongen-*`, `cd-sni-*` | Per-document generation scores and saved predictions for paired bootstrap intervals |
| Figure 3; Table 8; Appendix A.3 | `cd-sweep-*`, Qwen `*-layers-*` | Classification rank and layer sweeps; separate generation layer comparisons in the appendix text |
| Table 9; Appendix A.4 | `cd-squad-*`, `cd-squadsynth-*` | Real fitting questions in Table 9; generated questions in the appendix text |
| Table 3; Figure 4; §4.2 | `cd-demo-gsm8k-*`, `cd-demo-step-*`, `cd-demo-strict-*` | Paired 250-request streams. The masking-only control supplies the 44.4% accuracy reported in §4.2. |
| §4.2; Table 10 | `cd-offline-*`, `cd-bench-*` | Offline fitting on 70 logged requests; separate FP32 prefill microbenchmarks |
| Tables 4, 12; Figure 5 | `cd-vllm-*`, `cd-vllm2-*` | Uncached, prefix-cached, bare and adapter serving; concurrent document counts |
| Table 11 | `cd-engq-*` | Quality of fitted adapters exported to vLLM |
| §4.3 | [Engine fitting summaries](experiments/results/engine_fitting.json), [patched engine](experiments/vllm_fork/) | Direct updates during serving and a separate recording-graph timing comparison. Only aggregate measurements survive for these runs. |

### Inspect the recorded results

Run the Python commands from the repository root with [uv](https://docs.astral.sh/uv/getting-started/installation/). The [project file](pyproject.toml) defines separate dependency groups for figures, dataset preparation, experiments and vLLM. `uv run --locked` uses Python 3.11 and the versions in [uv.lock](uv.lock). The bootstrap uses only the standard library.

To reproduce the first row of Table 7, rescore the saved Mistral answers and compute a paired bootstrap interval:

```sh
uv run --locked experiments/bootstrap_ci.py experiments/data/bench_gsm8k_raw.jsonl online/resp experiments/results/cd-gsm8kraw-mistral-*
```

The expected difference is +0.5 percentage points on 600 GSM8K items (95% paired interval −3.3 to +4.2). The bootstrap resamples items within documents. Use `online/resp+own10` for sampled document-free passes where available. For classification, `ridge/last` denotes masking alone and `own10` denotes a 10% sampling probability. Mistral draw 43 has six tasks with sampled passes and twelve with masking alone. The SQuAD comparison uses twelve articles for Gemma and the eight complete articles for Mistral.

For Table 3, break-even is the first request after the switch at which cumulative GPU time falls to or below the cached baseline and stays there. For Table 4, divide 128 by the unrounded throughput in tokens per second to obtain GPU seconds per request. The 62% and 54% scenarios use published ideal block hit rates as assumed full-prefix request hit shares. The lifetime projections apply a 7% recording overhead throughout and a fitting share of 70/N.

### Rebuild the figures and paper

The vector figures are included. To regenerate the four numerical figures from the measurements:

```sh
for plot in generation_curves rank_sweep timed_stream engine; do
  uv run --locked --group figures "paper/plot_$plot.py"
done
```

To edit Figure 1, open `paper/figures/online-serving.svg` in Inkscape and export to `online-serving.pdf`. Build with TeX Live, including `xurl`, `natbib`, `microtype` and `booktabs`:

```sh
cd paper
pdflatex -halt-on-error paper.tex
bibtex paper
pdflatex -halt-on-error paper.tex
pdflatex -halt-on-error paper.tex
pdflatex -halt-on-error paper.tex
```

### Inputs and models

The [JSONL fixtures](experiments/data/) preserve the prompts, splits and order used for each experiment. Use these files for replay. Rebuilding from current upstream datasets can change examples and ordering.

* [Classification](experiments/build_ap_tasks.py): AG News, SST-2, TREC, CommonsenseQA, PIQA, SST-5, Rotten Tomatoes, MRPC, CB, COPA, CREAK and ARC-Easy. The script lists dataset repositories, splits and label mappings. Draws use `uv run --locked --group data experiments/build_ap_tasks.py options 42 400` and the same command with seed `43`.
* [Generation](experiments/build_bench.py): [GSM8K](https://huggingface.co/datasets/openai/gsm8k), [CommonGen](https://huggingface.co/datasets/allenai/common_gen) and [SQuAD](https://huggingface.co/datasets/rajpurkar/squad). GSM8K uses 8 demonstrations for quality, 24 for the long stream and 48 for the 8K serving benchmark. [Synthetic questions](experiments/build_synth_squad.py) use Gemma on the Amazon rainforest article.
* [Written instructions](experiments/build_sni.py): [Super-NaturalInstructions](https://huggingface.co/datasets/Muennighoff/natural-instructions), tasks 035, 1195, 957, 614, 670 and 418.

Download a local Hugging Face snapshot of [Gemma-2-2B-IT](https://huggingface.co/google/gemma-2-2b-it), [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) or [Mistral-7B-Instruct-v0.3](https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.3) as indicated in the manifest. The original model and dataset terms apply. Weights and generated adapter binaries are excluded; the export runs rebuild the adapters.

### Rerun a configuration

Start at the repository root on Linux. We used NVIDIA L40S GPUs (48 GB each). Some configurations use two GPUs, either for parallel shards or to keep the statistics on `cuda:1`. Use a CUDA build of PyTorch compatible with the host driver. The CPU smoke tests used PyTorch 2.6.0 and Transformers 4.53.3; the original GPU environment was not fully pinned.

```sh
export MODEL=/path/to/Mistral-7B-Instruct-v0.3
uv run --locked experiments/rerun.py cd-prox4-mistral-20261207-032544 --model "$MODEL" --dry-run
uv run --locked --group experiments experiments/rerun.py cd-prox4-mistral-20261207-032544 --model "$MODEL"
uv run --locked --group experiments experiments/rerun.py cd-demo-step-l20-r256-mistral-20261207-051201 --model "$MODEL"
```

Outputs go to a fresh `experiments/results/rerun/<run ID>/`. For the two explicitly numbered `samestream` shards, run each ID separately. For configurations with `shards: 2`, the launcher starts both workers.

### vLLM

Use a separate environment with a C/C++ compiler available. `bench_vllm.py` and `engine_quality.py` start a local server on port 8000. Run them one at a time. Throughput measurements use randomly initialized adapters of the specified shape; `engine_quality.py` fits and exports the adapter before measuring accuracy.

```sh
export VLLM_ENV="$PWD/.venv-vllm"
UV_PROJECT_ENVIRONMENT="$VLLM_ENV" uv sync --locked --group engine
uv run --locked --group experiments experiments/rerun.py cd-vllm2-mistral-ctx4k-20261207-011342 --model "$MODEL"
uv run --locked --group experiments experiments/rerun.py cd-engq-gsm8klong-mistral-20261207-035702 --model "$MODEL"
```

For the direct-update lifecycle, install a fresh copy of vLLM 0.34.0. `apply.py` edits that installation in place. The preparation step aligns the document to a cache page. Each run serves a comparison stream and a fitting stream, merges the adapter and evaluates the test questions.

```sh
UV_PROJECT_ENVIRONMENT=.venv-ocd uv sync --locked --group engine
ENGINE="$PWD/.venv-ocd/bin/python"
FORK=experiments/vllm_fork
OUT=experiments/results/rerun/lifecycle
mkdir -p "$OUT"
"$ENGINE" "$FORK/apply.py" "$("$ENGINE" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')/vllm"
uv run --locked --group experiments "$FORK/check_sums_prep.py" "$MODEL" "$OUT/prompts.pt" 250 "$OUT/test.json"
for N in 70 125; do
  "$ENGINE" "$FORK/lifecycle_step.py" "$MODEL" "$OUT/prompts.pt" "$OUT/test.json" "$OUT/$N" "$N" 16
  uv run --locked "$FORK/lifecycle_score.py" "$OUT/test.json" "$OUT/$N/lifecycle.json"
done
```

## Citation and license

If you use the code or results, please cite the [preprint](paper/paper.pdf). [CITATION.cff](CITATION.cff) provides the citation metadata.

The [MIT License](LICENSE) covers the original experiment and plotting code. It excludes the manuscript, figures, datasets, recorded results and third-party material. The original terms of the source datasets and models apply.
