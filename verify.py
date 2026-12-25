"""Recompute reported metrics from the saved predictions without a GPU or network."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

root = Path(__file__).parent


def read(name):
    return pd.read_csv(root / name)


pred = read("hw1/predictions.csv")
runs = read("hw1/results.csv")
epochs = read("hw1/epochs.csv")
assert len(pred) == 10000 and len(runs) == 18
for r in runs.itertuples():
    key = f"{r.model}_{r.seed}_{r.run}"
    assert np.isclose((pred[key] == pred.gold).mean(), r.test_acc)
    history = epochs[(epochs.model == r.model) & (epochs.seed == r.seed) & (epochs.run == r.run)]
    assert np.isclose(history.val_acc.max(), r.val_acc)
print("1 · 18 test accuracies and validation checkpoints OK")

votes = read("hw2/votes.csv")
items = read("hw2/items.csv")
decisions = read("hw2/decisions.csv").merge(items, validate="one_to_one")
assert len(decisions) == 2400 and decisions.split.eq("test").all()
assert votes.groupby("item").worker.nunique().eq(5).all()
assert np.array_equal(decisions.MV, votes.groupby("item").vote.mean().loc[decisions.item] > 0.5)
assert np.array_equal(decisions.DS, decisions.posterior >= 0.5)
for r in read("hw2/metrics.csv").itertuples():
    assert np.isclose((decisions[r.method] == decisions.gold).mean(), r.accuracy)
    assert np.isclose(f1_score(decisions.gold, decisions[r.method]), r.f1)
changes = decisions[(decisions.MV == 1) & (decisions.DS == 0)]
assert changes.gold.value_counts().to_dict() == {0: 81, 1: 52}
print("2 · 2,400 decisions, three methods and label changes OK")

errors = read("hw3/per_vector_mse.csv")
metrics = read("hw3/results.csv")
assert errors.shape == (1024, 9) and len(metrics) == 9
for r in metrics.itertuples():
    assert np.isclose(errors[f"{r.dataset}_{r.method.lower()}"].mean(), r.mse)
    assert np.isclose(r.mse, r.rmse**2) and 1 <= r.used_codes <= 256
assert (metrics.mse / metrics.nmse).groupby(metrics.dataset).std().max() < 1e-10
print("3 · Nine reconstruction errors OK")

reviews = read("hw4/reviews.csv")
assert reviews.input.is_unique
for log, raw in [("runs", "predictions"), ("windows", "window_predictions")]:
    outputs = read(f"hw4/{raw}.csv")
    for r in read(f"hw4/{log}.csv").itertuples():
        batch = outputs[outputs.name == r.name]
        gold = reviews[reviews.split == r.split]
        assert list(batch.text) == list(gold.input) and list(batch.gold) == list(gold.answer)
        assert np.isclose((batch.gold == batch.pred).mean(), r.accuracy)
        assert np.isclose(f1_score(batch.gold, batch.pred, labels=["+", "-"], average="macro"), r.macro_f1)
        assert (batch.input_tokens.sum(), batch.output_tokens.sum()) == (r.input_tokens, r.output_tokens)
calls = pd.read_json(root / "hw4/tuning_calls.jsonl", lines=True)
assert set(reviews[reviews.split == "test"].input).isdisjoint(calls.text)
tuning = json.loads((root / "hw4/tuning.json").read_text())
assert tuning["tokens"] == calls.groupby("role")[["input_tokens", "output_tokens"]].sum().to_dict("index")
print("4 · Test labels, accuracy, macro-F1, tokens and GEPA split OK")
