"""Verify the stored measurements offline."""

from pathlib import Path

import numpy as np
import pandas as pd


def verify(root: Path) -> None:
    errors = pd.read_csv(root / "per_vector_mse.csv")
    metrics = pd.read_csv(root / "results.csv")
    assert errors.shape == (1024, 12) and len(metrics) == 12
    assert set(metrics.method) == {"PQ", "AQ", "TREE", "HIERARCHICAL"}
    for r in metrics.itertuples():
        assert np.isclose(
            errors[f"{r.dataset}_{r.method.lower()}"].mean(), r.mse
        )
        assert np.isclose(r.mse, r.rmse**2) and 1 <= r.used_codes <= 256
    assert (metrics.mse / metrics.nmse).groupby(
        metrics.dataset
    ).std().max() < 1e-10
    print("3 · Twelve reconstruction errors OK")
