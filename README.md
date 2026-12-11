# CulminationNLI

Code and data for the paper *When Done Does Not Mean Finished: Probing Culmination Inferences of Large Language Models in Mandarin Chinese*.

In Mandarin, a perfective accomplishment such as 张三修了那辆车 'Zhangsan repaired the car' does not necessarily mean that the car was fixed. CulminationNLI asks native speakers and language models whether such sentences entail that the intended result was attained, across 12 premise conditions.

## Contents

```
data/                        CulminationNLI items and human judgments (see data/README.md)
code/
  simple_qa_vllm.py          prompts, label definitions, data loading; greedy generation
  score_labels_vllm.py       label probabilities, the method used in the paper
  compute_metrics.py         the metrics reported in the paper
requirements.txt
LICENSE
```

Model outputs are not included. They can be regenerated with the scripts below.

## Setup

The scripts use [vLLM](https://github.com/vllm-project/vllm) and need Linux with an NVIDIA GPU. On Windows, run them in WSL 2 (e.g. Ubuntu).

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The pinned versions of torch, transformers and vLLM are the ones used in the paper. Each run records the versions it used in its `summary.json`.

### Models

The paper evaluates the 24 open-weight models below. Download each one into a directory named after the last part of its repository name, since run names and `compute_metrics.py` use the directory name. For example:

```bash
hf download Qwen/Qwen3.5-2B --local-dir models/Qwen3.5-2B
```

Some repositories (e.g. Llama and Gemma) require accepting the model license on Hugging Face first. The GPU column gives the number of A100-40GB GPUs used in the paper; pass `--tensor-parallel-size 4` for the models that needed four.

| Model | Hugging Face repository | GPUs |
|---|---|---|
| Qwen3.5-0.8B | `Qwen/Qwen3.5-0.8B` | 1 |
| Qwen3.5-2B | `Qwen/Qwen3.5-2B` | 1 |
| Qwen3.5-4B | `Qwen/Qwen3.5-4B` | 1 |
| Qwen3.5-9B | `Qwen/Qwen3.5-9B` | 1 |
| Qwen3.5-27B | `Qwen/Qwen3.5-27B` | 4 |
| Qwen3.5-35B-A3B | `Qwen/Qwen3.5-35B-A3B` | 4 |
| Qwen3.5-122B-A10B | `Qwen/Qwen3.5-122B-A10B-GPTQ-Int4` | 4 |
| Hunyuan-0.5B | `tencent/Hunyuan-0.5B-Instruct` | 1 |
| Hunyuan-1.8B | `tencent/Hunyuan-1.8B-Instruct` | 1 |
| Hunyuan-4B | `tencent/Hunyuan-4B-Instruct` | 1 |
| Hunyuan-7B | `tencent/Hunyuan-7B-Instruct` | 1 |
| GLM-4-9B-0414 | `zai-org/GLM-4-9B-0414` | 1 |
| GLM-4.7-Flash | `zai-org/GLM-4.7-Flash` | 4 |
| Gemma-4-E2B | `google/gemma-4-E2B-it` | 1 |
| Gemma-4-E4B | `google/gemma-4-E4B-it` | 1 |
| Gemma-4-12B | `google/gemma-4-12B-it` | 1 |
| Gemma-4-26B-A4B | `google/gemma-4-26B-A4B-it` | 4 |
| Gemma-4-31B | `google/gemma-4-31B-it` | 4 |
| Llama-3.1-8B | `meta-llama/Llama-3.1-8B-Instruct` | 1 |
| Llama-3.1-70B | `hugging-quants/Meta-Llama-3.1-70B-Instruct-AWQ-INT4` | 4 |
| Phi-4 | `microsoft/phi-4` | 1 |
| Ministral-3-3B | `mistralai/Ministral-3-3B-Instruct-2512-BF16` | 1 |
| Ministral-3-8B | `mistralai/Ministral-3-8B-Instruct-2512-BF16` | 1 |
| Ministral-3-14B | `mistralai/Ministral-3-14B-Instruct-2512-BF16` | 1 |

## Quick test

Score the first 24 items with one prompt language and one strategy:

```bash
python code/score_labels_vllm.py --model models/Qwen3.5-2B \
    --prompt-languages zh --prompt-types zero-shot --limit 24 --output-dir /tmp/culmination_test
```

This takes about a minute with a 2B model, most of it for loading the model, and prints the mean label probabilities per condition. Write test runs outside `results/scores/`: `compute_metrics.py` needs runs that cover all 600 items.

If the GPU also drives a display (as under WSL), the default `--gpu-memory-utilization 0.9` may ask for more memory than is free. Lower it, e.g. to 0.5 for small models.

Run either script with `--help` to see all options.

## Scoring label probabilities

```bash
python code/score_labels_vllm.py --model models/Qwen3.5-2B
```

This runs both prompt languages (English, Chinese) × four strategies (zero-shot, one-shot, few-shot, chain-of-thought), 8 runs in all, and loads the model only once. Each run is written to `results/scores/<model>_<language>_<strategy>_<timestamp>/`.

For each item, the probability of each label is read from the model's distribution over the first token of the answer (the 20 most probable tokens), and the three probabilities are renormalized. With chain-of-thought, the reasoning is first generated greedily (at most 512 tokens), the model's own label line is removed, and the answer is read after "Label:" / "标签：". A label whose first token is not among the 20 most probable gets the smallest of their log-probabilities as an upper bound. When a tokenizer splits a Chinese label into byte tokens, the probability of the whole first character is used.


## Greedy generation

```bash
python code/simple_qa_vllm.py --model models/Qwen3.5-2B \
    --prompt-language en zh --prompt-type zero-shot one-shot few-shot chain-of-thought
```

Runs are written to `results/generations/`. Each line of `results.jsonl` has the generated text (`raw_prediction`) and the label parsed from it (`prediction`, `other` if no label can be parsed). The paper uses these outputs only to check that the most probable label agrees with the generated one: matched by `id` for the same model, prompt language and strategy, the two agree on 99.4% of the items without chain-of-thought and 97.9% with it.

## Metrics

After scoring the models, run

```bash
python code/compute_metrics.py
```

It reads every run in `results/scores/` and the human judgments in `data/filtered/`, and writes `results/metrics/runs.csv` (one row per run) and `results/metrics/refs.json`. Each run must cover all 600 items. The paper's tables use all 192 runs (24 models × 2 prompt languages × 4 strategies). The bootstrap uses a fixed seed, so the output is deterministic for given runs.

The five effects are differences in the mean probability of entailment, in percentage points, averaged over the 50 verbs:

| Effect | Conditions compared |
|---|---|
| `Wan` | with 完 (`Wan_Base`, `Wan_Indef_Base`, `In_Wan_Base`, `In_Wan_Indef_Base`) minus without (`Base`, `Indef_Base`, `In_Base`, `In_Indef_Base`) |
| `Done-Wan` | `Done` minus `Wan_Base` |
| `Dur` | `Base`, `Indef_Base`, `In_Base`, `In_Indef_Base` minus `For_Base`, `For_Indef_Base` |
| `Def` | definite minus bare object, over the eight conditions above with and without 完 |
| `Within` | with 在X内 minus without, over the same eight conditions |

The human effects are computed from the pooled judgments of each condition. Confidence intervals come from 2,000 bootstrap samples of verbs.


## Reproducibility

All decoding is greedy, so the random seed recorded with each run does not affect its outputs. Results can still differ slightly across GPUs because of numerical differences. With chain-of-thought, such a difference can change the generated reasoning and with it the answer for some items.

## License

The code is released under the MIT License (see `LICENSE`). The data in `data/` are released under the [Creative Commons Attribution-NonCommercial 4.0 International License](https://creativecommons.org/licenses/by-nc/4.0/) (CC BY-NC 4.0; see `data/LICENSE`).

