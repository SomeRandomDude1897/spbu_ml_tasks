"""Verify the stored measurements offline."""

from pathlib import Path

import numpy as np
import pandas as pd


def verify(root: Path) -> None:
    pred = pd.read_csv(root / "predictions.csv")
    runs = pd.read_csv(root / "results.csv")
    epochs = pd.read_csv(root / "epochs.csv")
    sweep = pd.read_csv(root / "pseudo_thresholds.csv")
    counts = pd.read_csv(root / "pseudo_confusion.csv")
    assert np.allclose(sweep.coverage, sweep.accepted / sweep.total)
    assert np.allclose(sweep.accuracy, sweep.correct / sweep.accepted)
    assert (counts.accepted <= counts.total).all()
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
    for r in runs[runs.run == "pseudo"].itertuples():
        group = sweep[(sweep.model == r.model) & (sweep.seed == r.seed)]
        matrix = counts[(counts.model == r.model) & (counts.seed == r.seed)]
        assert group.threshold.nunique() == 8
        assert group.sort_values("threshold").accepted.is_monotonic_decreasing
        assert group.total.eq(42000).all() and matrix.total.sum() == 42000
        selected = group[group.threshold == 0.95]
        assert (
            selected.accepted.item() == matrix.accepted.sum() == r.pseudo_count
        )
        diagonal = matrix[matrix.gold == matrix.pred]
        assert selected.correct.item() == diagonal.accepted.sum()
    print("1 · Test accuracies, validation checkpoints and pseudo-labels OK")
