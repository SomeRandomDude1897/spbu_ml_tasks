"""Verify the stored measurements offline."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score


def verify(root: Path) -> None:
    reviews = pd.read_csv(root / "reviews.csv")
    assert reviews.input.is_unique and (reviews.split == "test").sum() == 12
    for log, raw in [
        ("runs", "predictions"),
        ("windows", "window_predictions"),
    ]:
        outputs = pd.read_csv(root / f"{raw}.csv")
        raw_runs = pd.read_csv(root / f"{log}.csv")
        assert raw_runs.groupby("name").repeat.nunique().eq(3).all()
        if log == "windows":
            # The local budget is renewed at each calendar minute.
            totals = raw_runs.input_tokens + raw_runs.output_tokens
            per_minute = totals.groupby(raw_runs.start.str[:16]).sum()
            assert per_minute.max() <= raw_runs.quota_per_min.min()
        else:
            summary = pd.read_csv(root / "summary.csv").set_index("name")
            medians = raw_runs.groupby("name")[summary.columns].median()
            assert np.allclose(medians.loc[summary.index], summary)
        for r in raw_runs.itertuples():
            batch = outputs[outputs.name == r.name]
            gold = reviews[reviews.split == r.split]
            assert list(batch.text) == list(gold.input) and list(
                batch.gold
            ) == list(gold.answer)
            assert np.isclose((batch.gold == batch.pred).mean(), r.accuracy)
            assert np.isclose(
                f1_score(
                    batch.gold, batch.pred, labels=["+", "-"], average="macro"
                ),
                r.macro_f1,
            )
            assert (batch.input_tokens.sum(), batch.output_tokens.sum()) == (
                r.input_tokens,
                r.output_tokens,
            )
    calls = pd.read_json(root / "tuning_calls.jsonl", lines=True)
    assert set(reviews[reviews.split == "test"].input).isdisjoint(calls.text)
    tuning = json.loads((root / "tuning.json").read_text())
    assert tuning["tokens"] == calls.groupby("role")[
        ["input_tokens", "output_tokens"]
    ].sum().to_dict("index")
    print("4 · Test labels, accuracy, macro-F1, tokens and GEPA split OK")
