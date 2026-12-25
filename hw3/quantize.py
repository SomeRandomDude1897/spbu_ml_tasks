"""Compare 8-bit codes on held-out vectors."""

from itertools import product
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.datasets import fetch_20newsgroups
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import adjusted_rand_score, pairwise_distances_argmin
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

out = Path(__file__).parent
rng = np.random.default_rng(42)
d, n, m = 32, 4096, 1024
k, levels = 4, 4


def datasets():
    yield "Gaussian", rng.normal(size=(n, d)), rng.normal(size=(m, d)), None
    topics = ["rec.sport.hockey", "sci.space", "comp.graphics", "soc.religion.christian"]
    docs = []
    seen = set()
    for split, size in [("train", n), ("test", m)]:
        data = fetch_20newsgroups(
            data_home=".data", categories=topics, subset=split, remove=("headers", "footers", "quotes")
        )
        texts = np.array(data.data, dtype=object)
        groups = []
        for t in range(len(topics)):
            pool = [
                s for s in dict.fromkeys(texts[data.target == t]) if len(s.split()) >= 40 and s not in seen
            ]
            seen.update(pool)
            draws = rng.integers(len(pool), size=(size // len(topics), 6))
            groups.extend(" ".join(pool[j] for j in sample) for sample in draws)
        docs.append(groups)
    tfidf = TfidfVectorizer(stop_words="english", max_features=10000, sublinear_tf=True)
    svd = TruncatedSVD(n_components=d, random_state=42)
    train = normalize(svd.fit_transform(tfidf.fit_transform(docs[0])))
    test = normalize(svd.transform(tfidf.transform(docs[1])))
    yield "20 News", train, test, np.repeat(np.arange(len(topics)), m // len(topics))
    centers = rng.normal(size=(16, d))
    ids = rng.integers(16, size=n + m)
    points = centers[ids] + rng.normal(scale=0.20, size=(n + m, d))
    yield "Centers", points[:n], points[n:], ids[n:]


def fit(data):
    return KMeans(n_clusters=k, n_init=5, random_state=42).fit(data)


def pq(train, test):
    parts = []
    for x, y in zip(np.split(train, levels, axis=1), np.split(test, levels, axis=1)):
        model = fit(x)
        parts.append(model.cluster_centers_[model.predict(y)])
    return np.hstack(parts)


def aq(train, test):
    # Residual initialization, then joint encoding and least-squares updates.
    residual = train.copy()
    books = []
    for _ in range(levels):
        model = fit(residual)
        books.append(model.cluster_centers_)
        residual -= model.cluster_centers_[model.labels_]
    combos = np.array(list(product(range(k), repeat=levels)))
    design = np.eye(k)[combos].reshape(k**levels, levels * k)
    sums = design @ np.vstack(books)
    for _ in range(10):
        ids = pairwise_distances_argmin(train, sums)
        books = np.linalg.lstsq(design[ids], train, rcond=None)[0]
        sums = design @ books
    return sums[pairwise_distances_argmin(test, sums)]


def tree(train, test, depth=0):
    if depth == levels or len(train) < k:
        return np.broadcast_to(train.mean(axis=0), test.shape)
    model = fit(train)
    ids = model.predict(test)
    result = np.empty_like(test)
    for j in np.unique(ids):
        subset = train[model.labels_ == j]
        assert len(subset)
        result[ids == j] = tree(subset, test[ids == j], depth + 1)
    return result


rows, errors = [], {}
with threadpool_limits(limits=1):
    for name, train, test, labels in datasets():
        if labels is not None:
            clusters = KMeans(len(np.unique(labels)), n_init=10, random_state=42).fit(train)
            print(name, "test ARI", adjusted_rand_score(labels, clusters.predict(test)))
        for method in (pq, aq, tree):
            recon = method(train, test)
            assert test.shape == recon.shape and np.isfinite(recon).all()
            codes = len(np.unique(recon, axis=0))
            assert codes <= k**levels
            errors[f"{name}_{method.__name__}"] = np.mean((test - recon) ** 2, axis=1)
            mse = np.mean((test - recon) ** 2)
            nmse = mse / np.mean((test - train.mean(0)) ** 2)
            rows.append(
                {
                    "dataset": name,
                    "method": method.__name__.upper(),
                    "mse": mse,
                    "nmse": nmse,
                    "rmse": np.sqrt(mse),
                    "used_codes": codes,
                }
            )
pd.DataFrame(errors).to_csv(out / "per_vector_mse.csv", index=False)
df = pd.DataFrame(rows)
print(df)
df.to_csv(out / "results.csv", index=False)
fig, ax = plt.subplots(figsize=(8, 4))
for j, method in enumerate(["PQ", "AQ", "TREE"]):
    subset = df[df.method == method]
    bars = ax.bar(
        np.arange(3) + 0.25 * (j - 1),
        subset.nmse,
        width=0.24,
        label=method,
        color=["#27799b", "#c76834", "#4c8761"][j],
    )
    ax.bar_label(bars, fmt="%.3f", padding=3)
ax.set_xticks(np.arange(3), ["Случайные векторы", "Текстовые эмбеддинги", "Центры + шум"])
ax.set(ylabel="NMSE, меньше лучше", ylim=(0, 1.05))
ax.legend(ncols=3, loc="upper right")
fig.tight_layout()
fig.savefig(out / "errors.png", dpi=155)
