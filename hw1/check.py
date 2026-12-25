"""Verify the stored measurements offline."""

from pathlib import Path

import numpy as np
import pandas as pd


def verify(root: Path) -> None:
    pred = pd.read_csv(root / "predictions.csv")
    runs = pd.read_csv(root / "results.csv")
    epochs = pd.read_csv(root / "epochs.csv")
    assert len(pred) == 10000 and len(runs) == 18
    assert runs.groupby(["model", "run"]).seed.nunique().eq(3).all()
    assert set(runs.run) == {"base", "control", "pseudo"}
    for r in runs.itertuples():
        key = f"{r.model}_{r.seed}_{r.run}"
        assert np.isclose((pred[key] == pred.gold).mean(), r.test_acc)
        history = epochs[
            (epochs.model == r.model)
            & (epochs.seed == r.seed)
            & (epochs.run == r.run)
        ]
        assert np.isclose(history.val_acc.max(), r.val_acc)
    print("1 · 18 test accuracies and validation checkpoints OK")
