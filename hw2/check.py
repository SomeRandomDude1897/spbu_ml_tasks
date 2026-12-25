"""Verify the stored measurements offline."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score


def verify(root: Path) -> None:
    votes = pd.read_csv(root / "votes.csv")
    items = pd.read_csv(root / "items.csv")
    decisions = pd.read_csv(root / "decisions.csv").merge(
        items, validate="one_to_one"
    )
    assert len(decisions) == 2400 and decisions.split.eq("test").all()
    assert votes.groupby("item").worker.nunique().eq(5).all()
    assert np.array_equal(
        decisions.MV,
        votes.groupby("item").vote.mean().loc[decisions.item] > 0.5,
    )
    assert np.array_equal(decisions.DS, decisions.posterior >= 0.5)
    weights = pd.read_csv(root / "workers.csv").set_index("worker").weight
    votes["margin"] = (2 * votes.vote - 1) * votes.worker.map(weights)
    margin = votes.groupby("item").margin.sum().loc[decisions.item]
    assert np.array_equal(
        decisions.WMV, np.where(margin == 0, decisions.MV, margin > 0)
    )
    for r in pd.read_csv(root / "metrics.csv").itertuples():
        assert np.isclose(
            (decisions[r.method] == decisions.gold).mean(), r.accuracy
        )
        assert np.isclose(f1_score(decisions.gold, decisions[r.method]), r.f1)
    changes = decisions[(decisions.MV == 1) & (decisions.DS == 0)]
    assert changes.gold.value_counts().to_dict() == {0: 81, 1: 52}
    print("2 · 2,400 decisions, three methods and label changes OK")
