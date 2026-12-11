"""Prompts, data loading and greedy generation with vLLM for CulminationNLI.

- score_labels_vllm.py imports the prompts, labels, data loader and model loader from this file to read
  the probabilities of the three labels (the main method of the paper).
- Run this file directly to generate labels with greedy decoding. The paper uses these outputs to check
  that the most probable label agrees with the greedily generated one.
"""
import argparse
import hashlib
import json
import secrets
import sys
from collections import Counter
from datetime import datetime, timezone
from importlib import metadata
from itertools import count
from pathlib import Path

from transformers import AutoConfig, AutoTokenizer

# directories
SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_DATASET = SCRIPT_DIR.parent / "data" / "filtered" / "culmination_nli_zh.jsonl"
DEFAULT_OUTPUT_DIR = SCRIPT_DIR.parent / "results" / "generations"

# system settings
LABELS = ("entailment", "contradiction", "unknown")
MISTRAL_MODEL_TYPES = ("mistral", "mistral3", "ministral", "ministral3", "mixtral")

LABEL_ALIASES = {
    "true": "entailment",
    "false": "contradiction",
    "unknown": "unknown",
    "entailment": "entailment",
    "contradiction": "contradiction",
}

CHINESE_LABELS = {
    "entailment": "蕴含",
    "contradiction": "矛盾",
    "unknown": "未知",
}
PREDICTION_LABEL_ALIASES = {
    "en": LABEL_ALIASES,
    "zh": {CHINESE_LABELS[label]: label for label in LABELS},
}
GOLD_LABEL_ALIASES = {**LABEL_ALIASES, **PREDICTION_LABEL_ALIASES["zh"]}


SYSTEM_PROMPT = """You are solving a three-way natural language inference task.

Given a Premise and a Hypothesis, output exactly one label:

entailment
- The Hypothesis must be true if the Premise is true.

contradiction
- The Hypothesis must be false if the Premise is true.

unknown
- The Premise does not guarantee whether the Hypothesis is true or false.

Use only the information in the Premise.
Do not add explanations.
Return exactly one word: entailment, contradiction, or unknown."""

SYSTEM_PROMPT_ZH = """请完成一个三分类自然语言推断任务。

给定前提和假设，请从以下三个标签中选择一个：

蕴含
- 如果前提为真，假设必然为真。

矛盾
- 如果前提为真，假设必然为假。

未知
- 仅凭前提无法确定假设的真假。

请只依据前提中的信息。不要添加解释。
只输出一个标签：蕴含、矛盾或未知。"""

SYSTEM_PROMPTS = {"en": SYSTEM_PROMPT, "zh": SYSTEM_PROMPT_ZH}

SYSTEM_PROMPT_COT = """You are solving a three-way natural language inference task.

Given a Premise and a Hypothesis, choose one label:

entailment
- The Hypothesis must be true if the Premise is true.

contradiction
- The Hypothesis must be false if the Premise is true.

unknown
- The Premise does not guarantee whether the Hypothesis is true or false.

Use only the information in the Premise.
Give a brief step-by-step explanation:
1. Identify what the Premise explicitly states.
2. Check whether the Hypothesis must be true, must be false, or is left undecided.
3. Choose the corresponding label.

Use this output format:
Reasoning: <brief step-by-step explanation>
Label: <one of entailment, contradiction, unknown>

The final line must contain only "Label: " followed by exactly one label."""

SYSTEM_PROMPT_COT_ZH = """请完成一个三分类自然语言推断任务。

给定前提和假设，请从以下三个标签中选择一个：

蕴含
- 如果前提为真，假设必然为真。

矛盾
- 如果前提为真，假设必然为假。

未知
- 仅凭前提无法确定假设的真假。

请只依据前提中的信息，给出简短的分步推理：
1. 确认前提明确陈述了哪些信息。
2. 判断假设是否必然为真、必然为假，或仍无法确定。
3. 选择对应标签。

请使用以下输出格式：
推理：<简短的分步解释>
标签：<蕴含、矛盾或未知中的一个>

最后一行只能包含“标签：”和一个标签。"""

# The four worked examples of the human questionnaire, in questionnaire order; premise = context + newline +
# core sentence, as in normalize_item. Only the inference judgment is kept (no naturalness or lean ratings and
# no explanations), since the model outputs only a label. The example sentences stay in Chinese in the
# English prompts as well, like the test items.
FEW_SHOT_EXAMPLES = (
    (
        "李明早上要去学校参加考试。\n早上八点，李明已经坐在学校的教室里。",
        "八点的时候，李明在学校。",
        "entailment",
    ),
    (
        "周六下了一整天大雨。\n李明周六一直待在家里。",
        "李明周六去了公园。",
        "contradiction",
    ),
    (
        "李明下午去图书馆还书。\n李明下午去了图书馆。",
        "李明在图书馆遇到了同学。",
        "unknown",
    ),
    (
        "朋友约李明周日去爬山。\n周日那天，李明身处于山顶之上。",
        "李明周日上过山。",
        "entailment",
    ),
)

SYSTEM_PROMPT_FEW_SHOT = (
    SYSTEM_PROMPT
    + "\n\nExamples:\n"
    + "".join(
        f"Premise: {premise}\nHypothesis: {hypothesis}\nLabel: {label}\n\n"
        for premise, hypothesis, label in FEW_SHOT_EXAMPLES
    )
    + "For the next item, return only its label, without an explanation."
)

SYSTEM_PROMPT_FEW_SHOT_ZH = (
    SYSTEM_PROMPT_ZH
    + "\n\n示例：\n"
    + "".join(
        f"前提：{premise}\n假设：{hypothesis}\n标签：{CHINESE_LABELS[label]}\n\n"
        for premise, hypothesis, label in FEW_SHOT_EXAMPLES
    )
    + "对于接下来的题目，请只输出对应标签，不要添加解释。"
)

# The one-shot prompt uses only the first questionnaire example; its sentences also stay in Chinese in English
ONE_SHOT_PREMISE, ONE_SHOT_HYPOTHESIS, ONE_SHOT_LABEL = FEW_SHOT_EXAMPLES[0]

SYSTEM_PROMPT_ONE_SHOT = (
    SYSTEM_PROMPT
    + f"\n\nExample:\nPremise: {ONE_SHOT_PREMISE}\nHypothesis: {ONE_SHOT_HYPOTHESIS}\n"
    + f"Label: {ONE_SHOT_LABEL}\n\n"
    + "For the next item, return only its label, without an explanation."
)

SYSTEM_PROMPT_ONE_SHOT_ZH = (
    SYSTEM_PROMPT_ZH
    + f"\n\n示例：\n前提：{ONE_SHOT_PREMISE}\n假设：{ONE_SHOT_HYPOTHESIS}\n"
    + f"标签：{CHINESE_LABELS[ONE_SHOT_LABEL]}\n\n"
    + "对于接下来的题目，请只输出对应标签，不要添加解释。"
)

SYSTEM_PROMPTS_BY_TYPE = {
    "zero-shot": SYSTEM_PROMPTS,
    "chain-of-thought": {"en": SYSTEM_PROMPT_COT, "zh": SYSTEM_PROMPT_COT_ZH},
    "one-shot": {"en": SYSTEM_PROMPT_ONE_SHOT, "zh": SYSTEM_PROMPT_ONE_SHOT_ZH},
    "few-shot": {"en": SYSTEM_PROMPT_FEW_SHOT, "zh": SYSTEM_PROMPT_FEW_SHOT_ZH},
}

USER_PROMPT_TEMPLATES = {
    "en": "Premise: {premise}\nHypothesis: {hypothesis}\nLabel:",
    "zh": "前提：{premise}\n假设：{hypothesis}\n标签：",
}

USER_PROMPT_TEMPLATES_BY_TYPE = {
    "zero-shot": USER_PROMPT_TEMPLATES,
    "chain-of-thought": {
        "en": "Premise: {premise}\nHypothesis: {hypothesis}",
        "zh": "前提：{premise}\n假设：{hypothesis}",
    },
    "one-shot": USER_PROMPT_TEMPLATES,
    "few-shot": USER_PROMPT_TEMPLATES,
}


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
        "--prompt-language",
        nargs="+",
        choices=tuple(SYSTEM_PROMPTS),
        default=["en"],
        help="Language of the prompt and of the output labels: en (default) or zh; several can be given, e.g. en zh",
    )
    parser.add_argument(
        "--prompt-type",
        nargs="+",
        choices=tuple(SYSTEM_PROMPTS_BY_TYPE),
        default=["zero-shot"],
        help="Prompting strategy: zero-shot (default), chain-of-thought, one-shot or few-shot; several can be given. "
        "With several languages or strategies, the model is loaded once and all combinations are run in turn",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=None,
        help="Maximum number of generated tokens; by default 16 for zero-shot/one-shot/few-shot and 512 for "
        "chain-of-thought. If given, it applies to all strategies",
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


def normalize_label(value):
    """Map the Chinese or English labels of a dataset to the three NLI labels."""
    if isinstance(value, bool):
        value = "true" if value else "false"
    if not isinstance(value, str) or value.strip().lower() not in GOLD_LABEL_ALIASES:
        raise ValueError(f"Unsupported label: {value!r}")
    return GOLD_LABEL_ALIASES[value.strip().lower()]


def normalize_prediction(raw_prediction, prompt_language="en", prompt_type="zero-shot"):
    """Parse a complete label only. With CoT, only the last line is read; label words in the reasoning are ignored."""
    text = raw_prediction.replace("</answer>", "").strip()  # Hunyuan outputs </answer> after the answer
    if prompt_type == "chain-of-thought" and text:
        text = text.splitlines()[-1].strip()
        prefixes = ("label:",) if prompt_language == "en" else ("标签：", "标签:")
        for prefix in prefixes:
            if text.lower().startswith(prefix):
                text = text[len(prefix) :].strip()
                break
    if text.endswith((".", "。")):
        text = text[:-1].strip()
    if len(text) >= 2:
        quote_pair = text[0] + text[-1]
        if quote_pair in ('""', "''", "``") or (
            prompt_language == "zh" and quote_pair in ("“”", "‘’")
        ):
            text = text[1:-1].strip()
    return PREDICTION_LABEL_ALIASES[prompt_language].get(text.lower(), "other")


def normalize_item(item):
    if not isinstance(item, dict):
        raise ValueError("Each line must be a JSON object")
    row = dict(item)
    item_id = row.get("item_id") or row.get("id")
    if not isinstance(item_id, str) or not item_id.strip():
        raise ValueError("Missing or empty id/item_id")
    row["item_id"] = item_id
    row.setdefault("id", item_id)
    # This dataset has no gold labels; data with a label field also get `correct` and an accuracy
    label = row.get("label")
    row["gold_label"] = normalize_label(label) if label is not None else None
    context = row.get("context", "")
    premise = row.get("premise", "")
    if not isinstance(context, str) or not isinstance(premise, str):
        raise ValueError("context and premise must be strings")
    # Prepend the separately stored context to the premise, unless the premise already contains it.
    if context.strip() and context not in premise:
        premise = context + "\n" + premise
    if not premise.strip():
        raise ValueError("Missing or empty premise")
    if not isinstance(row.get("hypothesis"), str) or not row["hypothesis"].strip():
        raise ValueError("Missing or empty hypothesis")
    row["premise"] = premise
    row.setdefault("subtype", "unspecified")  # score_labels_vllm.py groups its statistics by condition
    return row


def load_jsonl(path):
    path = Path(path)
    rows = []
    seen_ids = set()
    with path.open("r", encoding="utf-8-sig") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                row = normalize_item(json.loads(line))
                if row["item_id"] in seen_ids:
                    raise ValueError(f"Duplicate item id: {row['item_id']}")
            except (ValueError, TypeError) as error:
                raise ValueError(f"{path}, line {line_number}: {error}") from error
            seen_ids.add(row["item_id"])
            rows.append(row)
    if not rows:
        raise ValueError(f"Empty dataset: {path}")
    return rows


def chat_prompt(tokenizer, messages):
    """Apply the chat template with thinking disabled, then append what some models always output before
    the answer, so that the model's first token is the answer:
    - Hunyuan: an empty thinking block and <answer>. The templates of the 0.5B-4B models already add the
      empty thinking block; the 7B template ignores enable_thinking, so the block is added by hand,
      otherwise the model first writes long reasoning.
    - GLM-4-0414: the template expects a newline after <|assistant|>, but its generation prompt lacks it."""
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    if "hunyuan" in Path(tokenizer.name_or_path).name.lower():
        if not prompt.endswith("</think>\n"):
            prompt += "<think>\n\n</think>\n"
        prompt += "<answer>\n"
    elif prompt.endswith("<|assistant|>"):
        prompt += "\n"
    return prompt


def build_messages(item, prompt_language="en", prompt_type="zero-shot"):
    user_prompt_template = USER_PROMPT_TEMPLATES_BY_TYPE[prompt_type][prompt_language]
    return [
        {
            "role": "system",
            "content": SYSTEM_PROMPTS_BY_TYPE[prompt_type][prompt_language],
        },
        {
            "role": "user",
            "content": user_prompt_template.format(
                premise=item["premise"],
                hypothesis=item["hypothesis"],
            ),
        },
    ]


def load_vllm(args):
    """vLLM runs only on Linux/WSL2, so it is imported inside the function."""
    from vllm import LLM

    config = AutoConfig.from_pretrained(args.model)
    tokenizer_kwargs = {}
    if config.model_type in MISTRAL_MODEL_TYPES:
        # The pre-tokenization regex of Mistral tokenizers is wrong; without this fix, text is tokenized incorrectly
        tokenizer_kwargs["fix_mistral_regex"] = True
    tokenizer = AutoTokenizer.from_pretrained(args.model, **tokenizer_kwargs)
    llm = LLM(
        model=args.model,
        dtype=args.dtype,
        seed=args.seed,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
        tensor_parallel_size=args.tensor_parallel_size,
    )
    return llm, tokenizer


def generate_predictions_vllm(llm, tokenizer, dataset, args):
    """Submit all items at once for greedy generation with vLLM; the outputs are in dataset order."""
    from vllm import SamplingParams

    prompts = []
    for item in dataset:
        prompt = chat_prompt(
            tokenizer, build_messages(item, args.prompt_language, args.prompt_type)
        )
        input_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
        prompts.append({"prompt_token_ids": input_ids})
    params = SamplingParams(temperature=0.0, max_tokens=args.max_new_tokens)
    outputs = llm.generate(prompts, params)
    return [
        tokenizer.decode(output.outputs[0].token_ids, skip_special_tokens=True).strip()
        for output in outputs
    ]


def build_summary(results, model_name):
    total = len(results)
    invalid = sum(result["prediction"] not in LABELS for result in results)
    labeled = [result for result in results if result["correct"] is not None]
    return {
        "model": model_name,
        "total": total,
        "invalid_predictions": invalid,
        "valid_output_rate": (total - invalid) / total if total else None,
        "prediction_counts": dict(
            sorted(Counter(r["prediction"] for r in results).items())
        ),
        "labeled_total": len(labeled),
        "accuracy": (
            sum(r["correct"] for r in labeled) / len(labeled) if labeled else None
        ),
    }


def create_run_directory(output_root, run_prefix):
    output_root = Path(output_root).expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime(
        "%Y%m%d-%H%M%S"
    )  # UTC time to the second; _1, _2, ... are appended if the name exists
    base_name = f"{run_prefix}_{timestamp}"
    for attempt in count():
        directory_name = f"{base_name}_{attempt}" if attempt else base_name
        run_dir = output_root / directory_name
        try:
            run_dir.mkdir()
        except FileExistsError:
            continue
        return run_dir


def main(argv=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    args = parse_args(argv)
    if args.seed is None:
        args.seed = secrets.randbits(32)
    print(f"Seed: {args.seed}", flush=True)
    dataset_path = Path(args.dataset).expanduser().resolve()
    try:
        dataset = load_jsonl(dataset_path)
    except (OSError, ValueError) as error:
        raise SystemExit(f"Failed to read the dataset: {error}") from error
    if args.limit is not None:
        dataset = dataset[: args.limit]
    print(f"Dataset: {dataset_path}")
    print(f"Items: {len(dataset)}")
    print(f"Model: {args.model}")
    llm, tokenizer = load_vllm(args)
    # Load the model once and run every prompt language × strategy, one result directory per combination
    for prompt_language in args.prompt_language:
        for prompt_type in args.prompt_type:
            max_new_tokens = args.max_new_tokens
            if max_new_tokens is None:
                max_new_tokens = 512 if prompt_type == "chain-of-thought" else 16
            run_args = argparse.Namespace(
                **{
                    **vars(args),
                    "prompt_language": prompt_language,
                    "prompt_type": prompt_type,
                    "max_new_tokens": max_new_tokens,
                }
            )
            run_one(run_args, llm, tokenizer, dataset, dataset_path)


def run_one(args, llm, tokenizer, dataset, dataset_path):
    """Run one prompt language × strategy with the loaded model."""
    print(
        f"\n=== Prompt language: {args.prompt_language} | strategy: {args.prompt_type} ==="
    )
    print(f"Max new tokens: {args.max_new_tokens}", flush=True)
    raw_predictions = generate_predictions_vllm(llm, tokenizer, dataset, args)
    model_path = Path(args.model)
    model_name = model_path.name
    if model_name in ("", ".."):
        model_name = model_path.resolve().name or "model"
    run_prefix = f"{model_name}_{args.prompt_language}_{args.prompt_type}"
    output_dir = create_run_directory(args.output_dir, run_prefix)
    results_path = output_dir / "results.jsonl"
    summary_path = output_dir / "summary.json"
    results = []
    with results_path.open("x", encoding="utf-8") as result_file:
        for item, raw_prediction in zip(dataset, raw_predictions):
            prediction = normalize_prediction(
                raw_prediction, args.prompt_language, args.prompt_type
            )
            expected = item["gold_label"]
            result = {
                **item,
                "seed": args.seed,
                "prompt_type": args.prompt_type,
                "raw_prediction": raw_prediction,
                "prediction": prediction,
                "correct": prediction == expected if expected is not None else None,
            }
            results.append(result)
            result_file.write(json.dumps(result, ensure_ascii=False) + "\n")
    summary = build_summary(results, model_name)
    summary["run_config"] = {
        "dataset": str(dataset_path),
        "dataset_sha256": hashlib.sha256(dataset_path.read_bytes()).hexdigest(),
        "evaluated_item_ids": [item["item_id"] for item in dataset],
        "model": args.model,
        "dtype": args.dtype,
        "seed": args.seed,
        "do_sample": False,
        "max_new_tokens": args.max_new_tokens,
        "limit": args.limit,
        "prompt_language": args.prompt_language,
        "prompt_type": args.prompt_type,
        "backend": "vllm",
        "tensor_parallel_size": args.tensor_parallel_size,
        "system_prompt": SYSTEM_PROMPTS_BY_TYPE[args.prompt_type][args.prompt_language],
        "user_prompt_template": USER_PROMPT_TEMPLATES_BY_TYPE[args.prompt_type][
            args.prompt_language
        ],
        "dependencies": {},
    }
    for package in ("torch", "transformers", "vllm"):
        try:
            summary["run_config"]["dependencies"][package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            summary["run_config"]["dependencies"][package] = "unavailable"
    with summary_path.open("x", encoding="utf-8") as summary_file:
        json.dump(summary, summary_file, ensure_ascii=False, indent=2)
    print(f"\nUnparsable outputs: {summary['invalid_predictions']}")
    if summary["labeled_total"]:
        print(
            f"Accuracy: {summary['accuracy']:.2%} ({summary['labeled_total']} labeled items)"
        )
    print(f"Per-item predictions: {results_path}")
    print(f"Summary: {summary_path}")


if __name__ == "__main__":
    main()
