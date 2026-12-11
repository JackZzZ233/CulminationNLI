"""Score the three NLI labels of every CulminationNLI item with vLLM (the method used in the paper).

For each item, the probability of each label is read from the first-token distribution at the answer
position. With chain-of-thought, the reasoning is generated greedily first, and the answer position
follows "Label:" / "标签：". All prompt languages × strategies are run for one model, and each run is
written to its own result directory.
"""
import argparse
import hashlib
import json
import math
import secrets
import sys
from collections import defaultdict
from importlib import metadata
from pathlib import Path

from simple_qa_vllm import (
    CHINESE_LABELS,
    DEFAULT_DATASET,
    LABELS,
    SCRIPT_DIR,
    SYSTEM_PROMPTS_BY_TYPE,
    USER_PROMPT_TEMPLATES_BY_TYPE,
    build_messages,
    chat_prompt,
    create_run_directory,
    load_jsonl,
    load_vllm,
)

DEFAULT_OUTPUT_DIR = SCRIPT_DIR.parent / "results" / "scores"
COT_MARKERS = {"en": ("label:",), "zh": ("标签：", "标签:")}
COT_SUFFIX = {"en": "Label:", "zh": "标签："}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--model",
        required=True,
        help="Path to the model directory; its name becomes the run name",
    )
    parser.add_argument(
        "--dataset", default=str(DEFAULT_DATASET), help="Items file (JSONL)"
    )
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR),
        help="Directory in which one directory per run is created",
    )
    parser.add_argument(
        "--prompt-languages",
        nargs="+",
        choices=("en", "zh"),
        default=["en", "zh"],
        help="Prompt languages to run (default: both)",
    )
    parser.add_argument(
        "--prompt-types",
        nargs="+",
        choices=tuple(SYSTEM_PROMPTS_BY_TYPE),
        default=["zero-shot", "one-shot", "few-shot", "chain-of-thought"],
        help="Prompting strategies to run (default: all four)",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=512,
        help="Maximum number of reasoning tokens (chain-of-thought only)",
    )
    parser.add_argument("--limit", type=int, help="Run only the first N items, for a quick test")
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed; drawn at random if not given. Pass an integer to reproduce a run",
    )
    parser.add_argument(
        "--dtype",
        choices=["bfloat16", "float16", "float32"],
        default="bfloat16",
        help="Activation dtype (default: bfloat16)",
    )
    parser.add_argument(
        "--top-logprobs",
        type=int,
        default=20,
        help="Number of most probable first tokens read per item (at most 20 by default in vLLM); "
        "a label whose first token is not among them gets an upper bound",
    )
    parser.add_argument(
        "--gpu-memory-utilization",
        type=float,
        default=0.9,
        help="Fraction of GPU memory that the model and the KV cache may use",
    )
    parser.add_argument(
        "--max-model-len",
        type=int,
        default=4096,
        help="Maximum context length; the prompts have only a few hundred tokens, so a small value saves memory",
    )
    parser.add_argument(
        "--tensor-parallel-size",
        type=int,
        default=1,
        help="Number of GPUs to split the model over (default 1); use 2 or 4 for models that do not fit on one GPU",
    )
    return parser.parse_args(argv)


def label_texts(language, prompt_type):
    """Label strings to score. With CoT, the English labels follow "Label:" and so carry a leading space."""
    if language == "zh":
        return {label: CHINESE_LABELS[label] for label in LABELS}
    space = " " if prompt_type == "chain-of-thought" else ""
    return {label: space + label for label in LABELS}


def encode_prompt(tokenizer, item, language, prompt_type):
    """Build and encode the prompt exactly as generate_predictions_vllm does."""
    prompt = chat_prompt(tokenizer, build_messages(item, language, prompt_type))
    return tokenizer(prompt, add_special_tokens=False)["input_ids"]


def add_cot_reasoning(llm, tokenizer, prefixes, language, max_new_tokens):
    """Generate the reasoning greedily, drop the model's own final label line, and end every prompt with
    "Label:" / "标签：" instead."""
    from vllm import SamplingParams

    outputs = llm.generate(
        [{"prompt_token_ids": ids} for ids in prefixes],
        SamplingParams(temperature=0.0, max_tokens=max_new_tokens),
    )
    new_prefixes, extras = [], []
    for ids, output in zip(prefixes, outputs):
        text = tokenizer.decode(
            output.outputs[0].token_ids, skip_special_tokens=True
        ).strip()
        cut = max(text.lower().rfind(marker) for marker in COT_MARKERS[language])
        reasoning = (text[:cut] if cut >= 0 else text).rstrip()
        suffix = (reasoning + "\n" if reasoning else "") + COT_SUFFIX[language]
        new_prefixes.append(
            ids + tokenizer(suffix, add_special_tokens=False)["input_ids"]
        )
        extras.append(
            {
                "raw_prediction": text,
                "cot_truncated": output.outputs[0].finish_reason == "length",
            }
        )
    return new_prefixes, extras


def first_char_tokens(tokenizer, ids):
    """Tokens from the start of a label up to its first complete character. Tokenizers such as those of
    Mistral, Llama and Phi-4 split 蕴 and 矛 into several byte tokens; looking only at the first byte would
    also count other characters that start with the same byte (e.g. 这, 请)."""
    for k in range(1, len(ids) + 1):
        if "�" not in tokenizer.decode(ids[:k]):
            return ids[:k]
    return ids


def score_labels(llm, prefixes, tails, top_logprobs):
    """One request per item: generate the first token after the prompt and read the log-probabilities of
    the three labels' first tokens from that step's distribution. The three first tokens differ, so the
    first token determines the label. All three probabilities come from one forward pass, the same
    distribution that the first step of greedy generation sees. (With one request per label, vLLM batching
    makes the distribution at the same position differ between requests, especially for MoE models, and the
    three probabilities can sum to well over 1.)
    tails holds the tokens of each label's first complete character. If that character is split into
    several byte tokens, a second request adds the conditional probabilities of the remaining bytes, giving
    the probability of the whole character."""
    from vllm import SamplingParams

    first = {label: tails[label][0] for label in LABELS}
    if len(set(first.values())) < len(LABELS):
        raise SystemExit(f"The labels share a first token and cannot be told apart by it: {tails}")
    outputs = llm.generate(
        [{"prompt_token_ids": ids} for ids in prefixes],
        SamplingParams(temperature=0.0, max_tokens=1, logprobs=top_logprobs),
    )
    rest = defaultdict(float)  # (item index, label) -> summed log-probability of the remaining byte tokens of the first character
    split = [
        (i, label)
        for i in range(len(prefixes))
        for label in LABELS
        if len(tails[label]) > 1
    ]
    if split:
        extra = llm.generate(
            [{"prompt_token_ids": prefixes[i] + tails[label]} for i, label in split],
            SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=1),
        )
        for (i, label), output in zip(split, extra):
            n = len(prefixes[i])
            rest[i, label] = sum(
                output.prompt_logprobs[n + j][tails[label][j]].logprob
                for j in range(1, len(tails[label]))
            )
    scores = []
    for i, output in enumerate(outputs):
        step = output.outputs[0].logprobs[
            0
        ]  # {token_id: Logprob}: the top_logprobs tokens plus the generated one
        floor = min(entry.logprob for entry in step.values())
        logprobs, outside = {}, []
        for label in LABELS:
            if first[label] in step:
                logprobs[label] = step[first[label]].logprob + rest[i, label]
            else:
                # Not among the top_logprobs tokens: the true value is at most the smallest of them, used as an upper bound
                logprobs[label] = floor
                outside.append(label)
        top = max(logprobs.values())
        total = sum(math.exp(value - top) for value in logprobs.values())
        scores.append(
            {
                "label_logprobs": logprobs,
                # Distribution renormalized over the three labels
                "probs": {
                    label: math.exp(value - top) / total
                    for label, value in logprobs.items()
                },
                # Total probability of the three labels before renormalization; a low value means the model wanted to output something else
                "label_mass": sum(math.exp(value) for value in logprobs.values()),
                "prediction": max(logprobs, key=logprobs.get),
                # Labels whose first token was not among the top_logprobs tokens; their probabilities are upper bounds
                "labels_outside_top_logprobs": outside,
            }
        )
    return scores


def mean(values):
    values = list(values)
    return sum(values) / len(values) if values else None


def summarize_rows(rows):
    labeled = [row for row in rows if row["gold_label"] is not None]
    return {
        "n": len(rows),
        "accuracy": mean(row["correct"] for row in labeled),
        # Mean probability of the gold label, i.e. the expected accuracy when sampling from the model
        "expected_accuracy": mean(row["probs"][row["gold_label"]] for row in labeled),
        "mean_probs": {
            label: mean(row["probs"][label] for row in rows) for label in LABELS
        },
        "mean_label_mass": mean(row["label_mass"] for row in rows),
        "min_label_mass": min(row["label_mass"] for row in rows),
        "n_labels_outside_top_logprobs": sum(
            bool(row["labels_outside_top_logprobs"]) for row in rows
        ),
    }


def build_summary(results):
    by_condition = defaultdict(list)
    for row in results:
        by_condition[row["subtype"]].append(row)
    return {
        **summarize_rows(results),
        "by_condition": {
            name: summarize_rows(rows) for name, rows in sorted(by_condition.items())
        },
    }


def print_summary(summary, language):
    names = CHINESE_LABELS if language == "zh" else {label: label for label in LABELS}
    header = "  ".join(f"P({names[label]})" for label in LABELS)
    print(f"\n{'Condition':<40} {'n':>4} {'Acc':>7} {'ExpAcc':>7}  {header}  Mass")
    for name, stats in [("All", summary), *summary["by_condition"].items()]:
        accuracy = "-" if stats["accuracy"] is None else f"{stats['accuracy']:.3f}"
        expected = (
            "-"
            if stats["expected_accuracy"] is None
            else f"{stats['expected_accuracy']:.3f}"
        )
        probs = "  ".join(f"{stats['mean_probs'][label]:.3f}" for label in LABELS)
        print(
            f"{name:<40} {stats['n']:>4} {accuracy:>7} {expected:>7}  {probs}  {stats['mean_label_mass']:.3f}"
        )


def main(argv=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = parse_args(argv)
    if args.seed is None:
        args.seed = secrets.randbits(32)
    dataset_path = Path(args.dataset).expanduser().resolve()
    dataset = load_jsonl(dataset_path)
    if args.limit is not None:
        dataset = dataset[: args.limit]
    model_name = Path(args.model).resolve().name
    print(
        f"Model: {args.model}\nDataset: {dataset_path} ({len(dataset)} items)\nSeed: {args.seed}"
    )

    llm, tokenizer = load_vllm(args)
    dependencies = {}
    for package in ("torch", "transformers", "vllm"):
        try:
            dependencies[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            dependencies[package] = "unavailable"

    for language in args.prompt_languages:
        for prompt_type in args.prompt_types:
            print(f"\n=== {model_name} | {language} | {prompt_type} ===", flush=True)
            prefixes = [
                encode_prompt(tokenizer, item, language, prompt_type)
                for item in dataset
            ]
            extras = [{} for _ in dataset]
            if prompt_type == "chain-of-thought":
                prefixes, extras = add_cot_reasoning(
                    llm, tokenizer, prefixes, language, args.max_new_tokens
                )
            texts = label_texts(language, prompt_type)
            tails = {
                label: first_char_tokens(
                    tokenizer, tokenizer(text, add_special_tokens=False)["input_ids"]
                )
                for label, text in texts.items()
            }
            scores = score_labels(llm, prefixes, tails, args.top_logprobs)

            results = []
            for item, extra, score in zip(dataset, extras, scores):
                gold = item["gold_label"]
                results.append(
                    {
                        **item,
                        "seed": args.seed,
                        "prompt_language": language,
                        "prompt_type": prompt_type,
                        **extra,
                        **score,
                        "correct": (
                            score["prediction"] == gold if gold is not None else None
                        ),
                    }
                )
            summary = {"model": model_name, **build_summary(results)}
            summary["run_config"] = {
                "method": "first_token_logprobs",
                "top_logprobs": args.top_logprobs,
                "dataset": str(dataset_path),
                "dataset_sha256": hashlib.sha256(dataset_path.read_bytes()).hexdigest(),
                "model": args.model,
                "dtype": args.dtype,
                "seed": args.seed,
                "limit": args.limit,
                "prompt_language": language,
                "prompt_type": prompt_type,
                "cot_max_new_tokens": (
                    args.max_new_tokens if prompt_type == "chain-of-thought" else None
                ),
                "tensor_parallel_size": args.tensor_parallel_size,
                "label_texts": texts,
                "label_token_ids": tails,
                "system_prompt": SYSTEM_PROMPTS_BY_TYPE[prompt_type][language],
                "user_prompt_template": USER_PROMPT_TEMPLATES_BY_TYPE[prompt_type][
                    language
                ],
                "dependencies": dependencies,
            }

            run_dir = create_run_directory(
                args.output_dir, f"{model_name}_{language}_{prompt_type}"
            )
            results_path = run_dir / "results.jsonl"
            summary_path = run_dir / "summary.json"
            with results_path.open("x", encoding="utf-8") as file:
                for row in results:
                    file.write(json.dumps(row, ensure_ascii=False) + "\n")
            with summary_path.open("x", encoding="utf-8") as file:
                json.dump(summary, file, ensure_ascii=False, indent=2)
            print_summary(summary, language)
            print(
                f"Items with a label whose first token is outside the top {args.top_logprobs}: {summary['n_labels_outside_top_logprobs']}"
            )
            if prompt_type == "chain-of-thought":
                print(f"Truncated reasoning: {sum(e['cot_truncated'] for e in extras)}")
            print(f"Per-item results: {results_path}\nSummary: {summary_path}")


if __name__ == "__main__":
    main()
