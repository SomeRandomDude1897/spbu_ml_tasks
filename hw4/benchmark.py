"""Measure Russian review classification with local Qwen models."""

import json
import logging
import re
import time
from datetime import datetime
from pathlib import Path
from typing import TypedDict

import matplotlib.pyplot as plt
import pandas as pd
import torch
from gepa import optimize
from gepa.adapters.default_adapter.default_adapter import EvaluationResult
from gepa.core.result import GEPAResult
from sklearn.metrics import f1_score
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Cache,
    GenerationConfig,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)

out = Path(__file__).resolve().parent
plt.rcParams.update({"svg.fonttype": "none", "svg.hashsalt": "hw4"})
type ModelPair = tuple[PreTrainedModel, PreTrainedTokenizerBase]
type Dialog = list[dict[str, str]]
type Row = dict[str, float | int | str]
reviews = pd.read_csv(out / "reviews.csv")
assert reviews.input.is_unique and set(reviews.answer) == {"+", "-"}
train, val, test = [
    reviews[reviews.split == part] for part in ("train", "val", "test")
]
ru = (
    "Определи тональность отзыва. Начни с + для положительного или "
    "- для отрицательного и кратко объясни решение."
)
en = (
    "Classify review sentiment. Start with + for positive or - for negative "
    "and briefly explain your decision."
)
short = (
    en.removesuffix(" and briefly explain your decision.")
    + ". Output the sign only."
)
compact = "Sentiment? + or - only."
few = (
    short
    + "\n"
    + "\n".join(f"{r.input} {r.answer}" for r in train.iloc[:4].itertuples())
)
seed_prompt = "Rate the review. Answer + or -."


class SearchLogger:
    def log(self, message: str) -> None:
        # Keep iteration details out of the results table.
        logging.getLogger(__name__).debug("%s", message)


class PrefixCache(TypedDict, total=False):
    prefix: list[int]
    kv: Cache


def load(size: str) -> ModelPair:
    name = f"Qwen2.5-{size}B-Instruct"
    local = out.parent / ".data" / name
    source = local if local.is_dir() else "Qwen/" + name
    tokenizer = AutoTokenizer.from_pretrained(source, padding_side="left")
    model = (
        AutoModelForCausalLM.from_pretrained(source, dtype=torch.bfloat16)
        .cuda()
        .eval()
    )
    return model, tokenizer


@torch.inference_mode()
def infer(
    pair: ModelPair,
    dialogs: list[Dialog],
    limit: int,
    cache: PrefixCache | None = None,
    sample: bool = False,
) -> tuple[list[str], list[int], list[int]]:
    model, tok = pair
    texts = [
        tok.apply_chat_template(d, tokenize=False, add_generation_prompt=True)
        for d in dialogs
    ]
    batch = tok(
        texts, padding=True, add_special_tokens=False, return_tensors="pt"
    ).to("cuda")
    width = batch.input_ids.shape[1]
    if limit == 1:
        # Constrained greedy decoding over two one-token labels.
        ids = [tok.convert_tokens_to_ids(c) for c in "+-"]
        assert tok.convert_ids_to_tokens(ids) == ["+", "-"]
        if cache is None:
            logits = model(**batch, use_cache=False, logits_to_keep=1).logits[
                :, -1, ids
            ]
        else:
            # Keep the shared system prompt, drop the previous review.
            assert len(texts) == 1
            if not cache:
                cache["prefix"] = tok.apply_chat_template(
                    dialogs[0][:1], tokenize=True
                )
            prefix = cache["prefix"]
            assert batch.input_ids[0, : len(prefix)].tolist() == prefix
            skip = len(prefix) if "kv" in cache else 0
            result = model(
                input_ids=batch.input_ids[:, skip:],
                past_key_values=cache.get("kv"),
                use_cache=True,
                logits_to_keep=1,
            )
            cache["kv"] = result.past_key_values
            cache["kv"].crop(len(prefix))
            return (
                ["+-"[result.logits[0, -1, ids].argmax().item()]],
                [width - skip],
                [1],
            )
        answers = ["+-"[i] for i in logits.argmax(1).tolist()]
        lengths = [1] * len(texts)
    else:
        config = GenerationConfig(
            max_new_tokens=limit,
            do_sample=sample,
            pad_token_id=tok.pad_token_id,
            eos_token_id=tok.eos_token_id,
        )
        generated = model.generate(**batch, generation_config=config)[
            :, width:
        ].tolist()
        lengths = [
            row.index(tok.eos_token_id) + 1
            if tok.eos_token_id in row
            else len(row)
            for row in generated
        ]
        answers = tok.batch_decode(generated, skip_special_tokens=True)
    return answers, batch.attention_mask.sum(1).tolist(), lengths


def dialog(prompt: str, text: str) -> Dialog:
    return [
        {"role": "system", "content": prompt},
        {"role": "user", "content": text},
    ]


def tune(small: ModelPair, large: ModelPair) -> GEPAResult:
    calls: list[Row] = []

    def invoke(
        role: str, pair: ModelPair, messages: Dialog, limit: int
    ) -> str:
        raw, inputs, outputs = infer(
            pair, [messages], limit, sample=role == "reflection"
        )
        calls.append(
            {
                "role": role,
                "input_tokens": inputs[0],
                "output_tokens": outputs[0],
                "prompt": messages[0]["content"],
                "text": messages[-1]["content"] if role == "task" else "",
                "response": raw[0],
            }
        )
        return raw[0]

    def evaluate(data: dict[str, str], response: str) -> EvaluationResult:
        expected = data["answer"]
        return EvaluationResult(
            float(response == expected),
            f"Correct sign is {expected}. Interpret the overall opinion.",
        )

    # GEPA inserts the current prompt and training feedback at these slots.
    template = (
        "You design better system prompts for small language models.\n"
        "The current prompt is too vague: <curr_param>\n"
        "Examples with classifier outputs and gold feedback:\n"
        "<side_info>\n"
        "Rewrite the system prompt from scratch. Give a clear decision "
        "rule for the errors seen above.\n"
        "Write 25 to 45 English words on interpreting the overall sentiment "
        "of a Russian customer review.\n"
        "Require a single symbol (+ positive, - negative). Do not repeat "
        "the old instruction.\n"
        "Return only the new system prompt in triple backticks."
    )
    begin = time.perf_counter()
    result = optimize(
        logger=SearchLogger(),
        seed_candidate={"prompt": seed_prompt},
        trainset=train.to_dict("records"),
        valset=val.to_dict("records"),
        task_lm=lambda messages: invoke("task", small, messages, 1),
        evaluator=evaluate,
        reflection_lm=lambda text: invoke(
            "reflection", large, [{"role": "user", "content": text}], 140
        ),
        reflection_prompt_template=template,
        reflection_minibatch_size=4,
        skip_perfect_score=False,
        max_metric_calls=250,
        seed=42,
    )
    elapsed = time.perf_counter() - begin
    log = pd.DataFrame(calls)
    assert log.loc[log.role == "reflection", "response"].nunique() > 1
    log.to_json(
        out / "tuning_calls.jsonl",
        orient="records",
        lines=True,
        force_ascii=False,
    )
    report = {
        "seconds": elapsed,
        "task_calls": result.total_metric_calls,
        "candidates": result.candidates,
        "val_accuracy": result.val_aggregate_scores,
        "best": result.best_idx,
        "tokens": log.groupby("role")[["input_tokens", "output_tokens"]]
        .sum()
        .to_dict("index"),
    }
    (out / "tuning.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False)
    )
    return result


def measure(
    name: str,
    size: float,
    pair: ModelPair,
    prompt: str,
    limit: int,
    batch_size: int,
    sample: pd.DataFrame = test,
) -> None:
    dialogs = [dialog(prompt, text) for text in sample.input]
    first_answers: list[str] = []
    for repeat in range(3):
        stamp = datetime.now().astimezone().isoformat(timespec="milliseconds")
        torch.cuda.synchronize()
        begin = time.perf_counter()
        answers, ins, outs = [], [], []
        cache: PrefixCache | None = {} if name == "KV cache" else None
        for i in range(0, len(dialogs), batch_size):
            stop = i + batch_size
            raw, incoming, outgoing = infer(
                pair, dialogs[i:stop], limit, cache
            )
            answers.extend(raw)
            ins.extend(incoming)
            outs.extend(outgoing)
        torch.cuda.synchronize()
        seconds = time.perf_counter() - begin
        pred = [
            m[1] if (m := re.match(r"^\s*([+-])", text)) else "?"
            for text in answers
        ]
        records.append(
            {
                "name": name,
                "size": size,
                "split": sample.split.iloc[0],
                "repeat": repeat + 1,
                "start": stamp,
                "batch": batch_size,
                "limit": limit,
                "seconds": seconds,
                "input_tokens": sum(ins),
                "output_tokens": sum(outs),
                "accuracy": (sample.answer == pred).mean(),
                "macro_f1": f1_score(
                    sample.answer, pred, labels=["+", "-"], average="macro"
                ),
                "invalid": pred.count("?"),
            }
        )
        # Save raw text once and verify deterministic repeats.
        if repeat:
            assert answers == first_answers
        else:
            first_answers = answers
            for text, gold, p, reply, a, b in zip(
                sample.input, sample.answer, pred, answers, ins, outs
            ):
                details.append(
                    {
                        "name": name,
                        "prompt": prompt,
                        "text": text,
                        "gold": gold,
                        "pred": p,
                        "response": reply,
                        "input_tokens": a,
                        "output_tokens": b,
                    }
                )


records: list[Row] = []
details: list[Row] = []


def main() -> None:
    torch.manual_seed(42)
    small, large = load("0.5"), load("1.5")
    for pair in [small, large]:
        infer(pair, [dialog(short, train.input.iloc[0])], 8)
    search = tune(small, large)
    experiments = [
        ("RU", ru, 48, 1),
        ("EN", en, 48, 1),
        ("Ponytail", short, 48, 1),
        ("Compact", compact, 48, 1),
        ("Constrained", compact, 1, 1),
        ("KV cache", compact, 1, 1),
        ("Batch", compact, 1, 12),
        ("Sign only", short, 1, 12),
        ("Few-shot", few, 1, 12),
        ("GEPA seed", seed_prompt, 1, 12),
        ("GEPA", search.best_candidate["prompt"], 1, 12),
    ]
    if search.best_idx == 0 and len(search.candidates) > 1:
        experiments.append(("GEPA alt", search.candidates[1]["prompt"], 1, 12))
    for name, prompt, limit, batch in experiments:
        measure(name, 0.5, small, prompt, limit, batch)
    measure("Large", 1.5, large, compact, 1, 12)
    for size, pair in [(0.5, small), (1.5, large)]:
        measure(f"Validation {size}", size, pair, compact, 1, 12, val)
    pd.DataFrame(records).to_csv(out / "runs.csv", index=False)
    pd.DataFrame(details).to_csv(out / "predictions.csv", index=False)
    summary = (
        pd.DataFrame(records)
        .groupby("name", sort=False)[
            [
                "seconds",
                "input_tokens",
                "output_tokens",
                "accuracy",
                "macro_f1",
                "invalid",
            ]
        ]
        .median()
    )
    summary.to_csv(out / "summary.csv")
    print(summary.to_string())
    plot_results(summary.iloc[: len(experiments) + 1])


def plot_results(plot: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=True)
    axes[0].barh(plot.index, 100 * plot.accuracy, color="#27799b")
    axes[0].set_xlabel("Accuracy, %")
    axes[0].invert_yaxis()
    axes[1].barh(plot.index, plot.input_tokens, label="Вход", color="#4c8761")
    axes[1].barh(
        plot.index,
        plot.output_tokens,
        left=plot.input_tokens,
        label="Выход",
        color="#c76834",
    )
    axes[1].legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncols=2)
    axes[1].set_xlabel("Токены")
    axes[2].barh(plot.index, 1000 * plot.seconds, color="#27799b")
    axes[2].set(xscale="log", xlabel="Время, мс (лог. шкала)")
    axes[2].set_xticks([20, 50, 100, 200], ["20", "50", "100", "200"])
    axes[2].minorticks_off()
    fig.tight_layout()
    fig.savefig(out / "benchmark.svg", metadata={"Date": None})


if __name__ == "__main__":
    main()
