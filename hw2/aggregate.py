"""Simulate relevance labels, calibrate weights and fit Dawid–Skene by EM."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

out = Path(__file__).parent
plt.rcParams.update({"svg.fonttype": "none", "svg.hashsalt": "hw2"})
n, workers, overlap, calibration = 3000, 40, 5, 600
names = np.array([f"A{i:02}" for i in range(workers)])


def simulate() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(42)
    activity = rng.lognormal(0, 0.85, workers)
    specificity = rng.uniform(0.72, 0.97, workers)
    sensitivity = rng.uniform(0.70, 0.97, workers)
    specificity[:9] = rng.uniform(0.32, 0.56, 9)  # liberal assessors
    sensitivity[9:15] = rng.uniform(0.35, 0.57, 6)  # strict assessors
    truth = rng.binomial(1, 0.41, n)
    hard = rng.random(n) < 0.22
    ids = np.stack(
        [
            rng.choice(
                workers, overlap, replace=False, p=activity / activity.sum()
            )
            for _ in truth
        ]
    )
    p_yes = np.where(truth[:, None], sensitivity[ids], 1 - specificity[ids])
    p_yes = np.where(hard[:, None], 0.45 * p_yes + 0.55 * 0.5, p_yes)
    votes = (rng.random(ids.shape) < p_yes).astype(int)
    return ids, votes, truth, hard


def save_data(
    ids: np.ndarray, votes: np.ndarray, truth: np.ndarray, hard: np.ndarray
) -> None:
    labels = pd.DataFrame(
        {
            "item": np.arange(n),
            "split": np.where(
                np.arange(n) < calibration, "calibration", "test"
            ),
            "gold": truth,
            "hard": hard,
        }
    )
    labels.to_csv(out / "items.csv", index=False)
    long = pd.DataFrame(
        {
            "item": np.repeat(np.arange(n), overlap),
            "worker": names[ids.ravel()],
            "vote": votes.ravel(),
        }
    )
    assert not long.duplicated(["item", "worker"]).any()
    long.to_csv(out / "votes.csv", index=False)


def counts(
    worker: np.ndarray, weights: np.ndarray | None = None
) -> np.ndarray:
    return np.bincount(
        worker.ravel(),
        weights=None if weights is None else weights.ravel(),
        minlength=workers,
    )


def dawid_skene(
    worker: np.ndarray, vote: np.ndarray
) -> tuple[np.ndarray, np.ndarray, float, np.ndarray, int]:
    # theta[a, t, v] = P(vote=v | truth=t, worker=a)
    posterior = (vote.sum(1) + 1) / (overlap + 2)
    for step in range(1, 201):
        prior = posterior.mean()
        # M-step: add one pseudo-count per cell to avoid zero likelihoods.
        theta = np.ones((workers, 2, 2))
        for t, mass in enumerate((1 - posterior, posterior)):
            for v in range(2):
                theta[:, t, v] += counts(worker, mass[:, None] * (vote == v))
        theta /= theta.sum(axis=2, keepdims=True)
        # E-step: log-likelihood ratios add across workers.
        contributions = np.log(theta[worker, 1, vote] / theta[worker, 0, vote])
        updated = expit(logit(prior) + contributions.sum(1))
        if np.max(np.abs(updated - posterior)) < 1e-8:
            return updated, theta, prior, contributions, step
        posterior = updated
    raise RuntimeError("EM failed to converge")


def plot_workers(stats: pd.DataFrame) -> None:
    freq = stats["count"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    axes[0].hist(freq, bins=10, color="#27799b", edgecolor="white")
    axes[0].set(
        xlabel="Оценок на асессора",
        ylabel="Асессоров",
        title="Распределение нагрузки",
    )
    axes[1].bar(np.arange(workers), freq, color="#27799b")
    axes[1].set(xlabel="Номер асессора", ylabel="Оценок", title="Активность")
    axes[2].scatter(
        stats.yes_rate,
        stats.accuracy,
        s=12 + freq / 6,
        alpha=0.7,
        color="#bf5c30",
    )
    axes[2].margins(x=0.12, y=0.12)
    axes[2].set(
        xlabel="Доля голосов «релевантен»",
        ylabel="Доля верных",
        title="Размер точки зависит от нагрузки",
    )
    for i in [
        stats.accuracy.idxmin(),
        stats.accuracy.idxmax(),
        stats["count"].idxmax(),
    ]:
        axes[2].annotate(
            names[i],
            (stats.yes_rate[i], stats.accuracy[i]),
            xytext=(3, -10),
            textcoords="offset points",
        )
    fig.tight_layout()
    fig.savefig(out / "workers.svg", metadata={"Date": None})


def write_cases(
    changed: np.ndarray,
    gold: np.ndarray,
    prior: float,
    prob: np.ndarray,
    a: np.ndarray,
    v: np.ndarray,
    terms: np.ndarray,
    theta: np.ndarray,
) -> None:
    lines = [
        "# Четыре смены решения",
        "",
        (
            "1 означает «релевантен», 0 означает «нерелевантен»."
            " Взяты первые два ID каждого исхода."
        ),
        (
            f"Начальный вклад частоты класса log(P(1)/P(0))"
            f" равен **{logit(prior):+.3f}**."
        ),
        (
            "В строке матрицы указан истинный класс, в столбце — голос."
            " Вклад равен ln(p₁ᵥ / p₀ᵥ)."
        ),
        (
            "Положительный вклад поддерживает 1, отрицательный"
            " поддерживает 0. В таблицах показаны оценки EM."
        ),
        "",
    ]
    for target in [0, 1]:
        examples = np.flatnonzero(changed & (gold == target))[:2]
        assert len(examples) == 2
        for i in examples:
            outcome = "исправление" if target == 0 else "ошибка"
            lines += [
                f"## Объект {i + calibration} · {outcome}",
                "",
                (
                    f"MV = 1 ({v[i].sum()} из 5), DS = 0, эталон = {target}."
                    f" Вероятность класса 1 равна {prob[i]:.3f}."
                ),
                "",
                "|Асессор|Голос|p₀₀|p₀₁|p₁₀|p₁₁|Вклад|",
                "|---|---:|---:|---:|---:|---:|---:|",
            ]
            for w, vote, value in zip(a[i], v[i], terms[i]):
                cells = "|".join(f"{p:.3f}" for p in theta[w].flat)
                lines.append(f"|{names[w]}|{vote}|{cells}|{value:+.3f}|")
            j, k = terms[i].argmin(), terms[i].argmax()
            w, vote = a[i, j], v[i, j]
            odds = logit(prob[i])
            lines += [
                "",
                (
                    f"Сильнее всего к 0 сдвинул {names[w]}."
                    f" Его голос {vote} в "
                    f"{theta[w, 0, vote] / theta[w, 1, vote]:.2f}"
                    f" раза вероятнее при классе 0. "
                    f"Самый сильный аргумент за 1"
                    f" дал {names[a[i, k]]} ({terms[i, k]:+.3f}). "
                    f"С учётом априорного вклада сумма равна {odds:+.3f}. "
                    f"Без голоса {names[w]} при тех же матрицах"
                    f" она составила бы {odds - terms[i, j]:+.3f}, "
                    f"то есть решение было бы {int(odds - terms[i, j] >= 0)}."
                ),
                "",
            ]
    (out / "cases.md").write_text("\n".join(lines))


def main() -> None:
    ids, votes, truth, hard = simulate()
    save_data(ids, votes, truth, hard)
    cal, test = slice(None, calibration), slice(calibration, None)
    correct = votes == truth[:, None]
    # Estimate worker weights from calibration labels alone.
    reliability = (counts(ids[cal], correct[cal]) + 1) / (counts(ids[cal]) + 2)
    weights = np.maximum(0, logit(reliability))
    a, v, gold = ids[test], votes[test], truth[test]
    mv = (v.mean(1) > 0.5).astype(int)
    margin = (weights[a] * (2 * v - 1)).sum(1)
    wmv = np.where(margin == 0, mv, margin > 0).astype(int)
    prob, theta, prior, terms, steps = dawid_skene(a, v)
    ds = (prob >= 0.5).astype(int)
    assert np.allclose(theta.sum(2), 1) and np.allclose(
        logit(prob), logit(prior) + terms.sum(1)
    )
    scores = []
    for method, pred in [("MV", mv), ("WMV", wmv), ("DS", ds)]:
        tn, fp, fn, tp = confusion_matrix(gold, pred).ravel()
        scores.append(
            {
                "method": method,
                "accuracy": accuracy_score(gold, pred),
                "precision": precision_score(gold, pred),
                "recall": recall_score(gold, pred),
                "f1": f1_score(gold, pred),
                "TN": tn,
                "FP": fp,
                "FN": fn,
                "TP": tp,
            }
        )
    pd.DataFrame(scores).to_csv(out / "metrics.csv", index=False)
    pd.DataFrame(
        {
            "item": np.arange(calibration, n),
            "MV": mv,
            "WMV": wmv,
            "DS": ds,
            "posterior": prob,
        }
    ).to_csv(out / "decisions.csv", index=False)

    freq = counts(ids)
    stats = pd.DataFrame(
        {
            "worker": names,
            "count": freq,
            "yes_rate": counts(ids, votes) / freq,
            "accuracy": counts(ids, correct) / freq,
            "calibration_n": counts(ids[cal]),
            "weight": weights,
            "p00": theta[:, 0, 0],
            "p01": theta[:, 0, 1],
            "p10": theta[:, 1, 0],
            "p11": theta[:, 1, 1],
        }
    )
    stats.to_csv(out / "workers.csv", index=False)
    plot_workers(stats)
    changed = (mv == 1) & (ds == 0)
    print(pd.DataFrame(scores).to_string(index=False))
    write_cases(changed, gold, prior, prob, a, v, terms, theta)
    yes = votes.sum(1)
    agreement = 1 - (2 * yes * (overlap - yes)).mean() / (
        overlap * (overlap - 1)
    )
    chance = votes.mean() ** 2 + (1 - votes.mean()) ** 2
    print(
        "Pairwise agreement, Fleiss kappa:",
        agreement,
        (agreement - chance) / (1 - chance),
    )
    print(f"EM steps: {steps}, prior: {prior:.4f}")
    print("Accuracy (easy/hard):", correct[~hard].mean(), correct[hard].mean())
    print("1 to 0 by gold label:", np.bincount(gold[changed]))


if __name__ == "__main__":
    main()
