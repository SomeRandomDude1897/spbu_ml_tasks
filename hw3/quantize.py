"""Compare 8-bit codes on held-out vectors."""

from collections.abc import Iterator
from itertools import combinations, pairwise, permutations, product
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from sklearn.cluster import KMeans
from sklearn.datasets import fetch_20newsgroups
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import adjusted_rand_score, pairwise_distances_argmin
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

out = Path(__file__).resolve().parent
plt.rcParams.update({"svg.fonttype": "none", "svg.hashsalt": "hw3"})
d, n, m = 32, 4096, 1024
k, levels = 4, 4
combinations_grid = np.array(list(product(range(k), repeat=levels)))


def datasets() -> Iterator[
    tuple[str, np.ndarray, np.ndarray, np.ndarray | None]
]:
    rng = np.random.default_rng(42)
    yield "Gaussian", rng.normal(size=(n, d)), rng.normal(size=(m, d)), None
    topics = [
        "rec.sport.hockey",
        "sci.space",
        "comp.graphics",
        "soc.religion.christian",
    ]
    docs = []
    seen = set()
    for split, size in [("train", n), ("test", m)]:
        data = fetch_20newsgroups(
            data_home=out.parent / ".data",
            categories=topics,
            subset=split,
            remove=("headers", "footers", "quotes"),
        )
        texts = np.array(data.data, dtype=object)
        groups = []
        for t in range(len(topics)):
            pool = [
                s
                for s in dict.fromkeys(texts[data.target == t])
                if len(s.split()) >= 40 and s not in seen
            ]
            seen.update(pool)
            draws = rng.integers(len(pool), size=(size // len(topics), 6))
            groups.extend(
                " ".join(pool[j] for j in sample) for sample in draws
            )
        docs.append(groups)
    tfidf = TfidfVectorizer(
        stop_words="english", max_features=10000, sublinear_tf=True
    )
    svd = TruncatedSVD(n_components=d, random_state=42)
    train = normalize(svd.fit_transform(tfidf.fit_transform(docs[0])))
    test = normalize(svd.transform(tfidf.transform(docs[1])))
    yield (
        "20 News",
        train,
        test,
        np.repeat(np.arange(len(topics)), m // len(topics)),
    )
    centers = rng.normal(size=(16, d))
    ids = rng.integers(16, size=n + m)
    points = centers[ids] + rng.normal(scale=0.20, size=(n + m, d))
    yield "Centers", points[:n], points[n:], ids[n:]


def fit(data: np.ndarray) -> KMeans:
    return KMeans(n_clusters=k, n_init=5, random_state=42).fit(data)


def pq(train: np.ndarray, test: np.ndarray) -> np.ndarray:
    parts = []
    for x, y in zip(
        np.split(train, levels, axis=1), np.split(test, levels, axis=1)
    ):
        model = fit(x)
        parts.append(model.cluster_centers_[model.predict(y)])
    return np.hstack(parts)


def aq(train: np.ndarray, test: np.ndarray) -> np.ndarray:
    # Residual initialization, then joint encoding and least-squares updates.
    residual = train.copy()
    books = []
    for _ in range(levels):
        model = fit(residual)
        books.append(model.cluster_centers_)
        residual -= model.cluster_centers_[model.labels_]
    design = np.eye(k)[combinations_grid].reshape(k**levels, levels * k)
    sums = design @ np.vstack(books)
    for _ in range(10):
        ids = pairwise_distances_argmin(train, sums)
        coefficients = np.linalg.lstsq(design[ids], train, rcond=None)[0]
        sums = design @ coefficients
    return sums[pairwise_distances_argmin(test, sums)]


def topologies() -> Iterator[list[tuple[int, int]]]:
    # Every four-node tree is a star or a path. Orient edges from the root.
    for root in range(levels):
        yield [(root, j) for j in range(levels) if j != root]
    for path in permutations(range(levels)):
        if path[0] < path[-1]:
            yield list(pairwise(path))


def tree(train: np.ndarray, test: np.ndarray) -> np.ndarray:
    codes = np.column_stack(
        [fit(block).labels_ for block in np.split(train, levels, axis=1)]
    )
    edges = list(combinations(range(levels), 2))
    trees = list(topologies())
    edge_ids = np.array(
        [[edges.index(tuple(sorted(edge))) for edge in path] for path in trees]
    )
    for _ in range(10):
        # Fit each coordinate to two books. For a fixed tree, the cheapest
        # edge can be selected independently for every coordinate.
        design = np.eye(k)[codes]
        weights, errors = [], []
        for i, j in edges:
            pair = np.hstack((design[:, i], design[:, j]))
            coefficients = np.linalg.lstsq(pair, train, rcond=None)[0]
            weights.append(coefficients.reshape(2, k, d))
            errors.append(np.square(train - pair @ coefficients).sum(0))
        losses = np.asarray(errors)[edge_ids]
        best = losses.min(axis=1).sum(axis=1).argmin()
        assignment = edge_ids[best, losses[best].argmin(axis=0)]
        books = np.zeros((levels, k, d))
        for index, (i, j) in enumerate(edges):
            mask = assignment == index
            books[i][:, mask] = weights[index][0][:, mask]
            books[j][:, mask] = weights[index][1][:, mask]
        updated = encode_tree(train, books, trees[best])
        if np.array_equal(codes, updated):
            break
        codes = updated

    codes = encode_tree(test, books, trees[best])
    reconstruction = books[np.arange(levels), codes].sum(axis=1)
    # Check the dynamic program against all 256 sums on held-out examples.
    candidates = books[np.arange(levels), combinations_grid].sum(axis=1)
    exact = candidates[pairwise_distances_argmin(test, candidates)]
    assert np.allclose(
        np.linalg.norm(test - reconstruction, axis=1),
        np.linalg.norm(test - exact, axis=1),
    )
    return reconstruction


def encode_tree(
    points: np.ndarray, books: np.ndarray, path: list[tuple[int, int]]
) -> np.ndarray:
    # Nonadjacent books have disjoint support, so only edges contribute
    # cross terms to the squared reconstruction error.
    costs = (books**2).sum(axis=2)[:, None, :] - 2 * points @ books.transpose(
        0, 2, 1
    )
    choices = {}
    for parent, child in reversed(path):
        cross = 2 * books[parent] @ books[child].T
        options = costs[child, :, None, :] + cross
        choices[child] = options.argmin(axis=2)
        costs[parent] += options.min(axis=2)

    # Decode the best root first, then recover the stored child choices.
    root = path[0][0]
    codes = np.empty((len(points), levels), dtype=int)
    codes[:, root] = costs[root].argmin(axis=1)
    for parent, child in path:
        codes[:, child] = choices[child][
            np.arange(len(points)), codes[:, parent]
        ]
    return codes


def hierarchical(
    train: np.ndarray, test: np.ndarray, depth: int = 0
) -> np.ndarray:
    if depth == levels or len(train) < k:
        return np.broadcast_to(train.mean(axis=0), test.shape)
    model = fit(train)
    ids = model.predict(test)
    result = np.empty_like(test)
    for j in np.unique(ids):
        subset = train[model.labels_ == j]
        assert len(subset)
        result[ids == j] = hierarchical(subset, test[ids == j], depth + 1)
    return result


def plot_projection(
    ax: Axes,
    name: str,
    train: np.ndarray,
    test: np.ndarray,
    labels: np.ndarray | None,
) -> None:
    # Each dataset has its own basis. Only held-out points are displayed.
    pca = PCA(n_components=2, svd_solver="full").fit(train)
    points = pca.transform(test)
    assert points.shape == (m, 2) and np.isfinite(points).all()
    variance = pca.explained_variance_ratio_
    titles = {
        "Gaussian": "Случайные векторы",
        "20 News": "Текстовые эмбеддинги",
        "Centers": "Синтетические кластеры",
    }
    ax.set_title(f"{titles[name]}\nPC1 + PC2 · {variance.sum():.1%}", pad=10)
    ax.set_xlabel(f"PC1 · {variance[0]:.1%}")
    ax.set_ylabel(f"PC2 · {variance[1]:.1%}")
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_box_aspect(1)
    ax.grid(alpha=0.16)
    ax.set_axisbelow(True)
    if labels is None:
        ax.scatter(*points.T, s=9, alpha=0.48, c="#27799b", linewidths=0)
        return
    groups = np.unique(labels)
    palette = plt.get_cmap("tab20" if name == "Centers" else "tab10")
    for group in groups:
        ax.scatter(
            *points[labels == group].T,
            s=10,
            alpha=0.65,
            color=palette(int(group)),
            linewidths=0,
        )
    if name == "20 News":
        # fetch_20newsgroups numbers the selected categories alphabetically.
        ax.legend(
            ["Графика", "Хоккей", "Космос", "Христианство"],
            loc="upper center",
            bbox_to_anchor=(0.5, -0.18),
            ncols=2,
            frameon=False,
            markerscale=2,
        )


def main() -> None:
    rows, errors = [], {}
    projections, panels = plt.subplots(1, 3, figsize=(13, 5.5))
    with threadpool_limits(limits=1):
        for ax, (name, train, test, labels) in zip(
            panels, datasets(), strict=True
        ):
            plot_projection(ax, name, train, test, labels)
            if labels is not None:
                clusters = KMeans(
                    len(np.unique(labels)), n_init=10, random_state=42
                ).fit(train)
                print(
                    name,
                    "test ARI",
                    adjusted_rand_score(labels, clusters.predict(test)),
                )
            for method in (pq, aq, tree, hierarchical):
                recon = method(train, test)
                assert test.shape == recon.shape and np.isfinite(recon).all()
                codes = len(np.unique(recon, axis=0))
                assert codes <= k**levels
                errors[f"{name}_{method.__name__}"] = np.mean(
                    (test - recon) ** 2, axis=1
                )
                mse = errors[f"{name}_{method.__name__}"].mean()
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
    projections.tight_layout()
    projections.savefig(out / "pca.svg", metadata={"Date": None})
    pd.DataFrame(errors).to_csv(out / "per_vector_mse.csv", index=False)
    df = pd.DataFrame(rows)
    print(df)
    df.to_csv(out / "results.csv", index=False)
    fig, ax = plt.subplots(figsize=(11, 4))
    for j, method in enumerate(df.method.unique()):
        subset = df[df.method == method]
        bars = ax.bar(
            np.arange(3) + 0.22 * (j - 1.5),
            subset.nmse,
            width=0.21,
            label=method if j < 3 else "Hierarchical",
            color=["#27799b", "#c76834", "#4c8761", "#76599f"][j],
        )
        ax.bar_label(bars, fmt="%.3f", padding=3)
    ax.set_xticks(
        np.arange(3),
        ["Случайные векторы", "Текстовые эмбеддинги", "Центры + шум"],
    )
    ax.set(ylabel="NMSE, меньше лучше", ylim=(0, 1.05))
    ax.legend(ncols=4, loc="upper right")
    fig.tight_layout()
    fig.savefig(out / "errors.svg", metadata={"Date": None})


if __name__ == "__main__":
    main()
