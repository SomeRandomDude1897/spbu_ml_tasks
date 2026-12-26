"""Semi-supervised Fashion-MNIST. Run from the repository root."""

import copy
import hashlib
from pathlib import Path
from urllib.request import urlretrieve

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix
from torch import nn
from torch.nn import functional
from torchvision.datasets import FashionMNIST

out = Path(__file__).resolve().parent
cache = out.parent / ".data"
plt.rcParams.update({"svg.fonttype": "none", "svg.hashsalt": "hw1"})
seeds = (42, 43, 44)
threshold = 0.95
architectures = ("CNN", "ResNet")
base_stages = [(0, 4, 8)]
tuning_stages = [(1, 1, 2), (1, 2, 3), (2, 3, 4), (3, 4, 7)]
type Batch = tuple[torch.Tensor, torch.Tensor]
type Row = dict[str, int | float | str]
device = "cuda" if torch.cuda.is_available() else "cpu"
torch.backends.cudnn.deterministic = True
torch.set_float32_matmul_precision("high")


def images(dataset: FashionMNIST) -> torch.Tensor:
    return dataset.data.to(device).float().unsqueeze(1) / 255


def load_data() -> tuple[Batch, Batch, Batch, Batch]:
    raw = cache / "FashionMNIST/raw"
    raw.mkdir(parents=True, exist_ok=True)
    for name, checksum in FashionMNIST.resources:
        path = raw / name
        if not path.exists():
            url = (
                "https://raw.githubusercontent.com/zalandoresearch/"
                "fashion-mnist/master/data/fashion/"
            )
            urlretrieve(url + name, path)
        if hashlib.md5(path.read_bytes()).hexdigest() != checksum:
            raise ValueError(f"Bad checksum: {path}")
    train = FashionMNIST(cache, download=True)
    test = FashionMNIST(cache, train=False, download=True)
    x = images(train)
    # Only the labeled and validation partitions expose training targets.
    generator = torch.Generator().manual_seed(42)
    labeled, valid, hidden = torch.randperm(len(x), generator=generator).split(
        [12000, 6000, 42000]
    )
    return (
        (x[labeled], train.targets[labeled].to(device)),
        (x[valid], train.targets[valid].to(device)),
        (x[hidden], hidden),
        (images(test), test.targets),
    )


class Residual(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.branch = nn.Sequential(
            nn.Conv2d(width, width, 3, padding=1, bias=False),
            nn.BatchNorm2d(width),
            nn.ReLU(),
            nn.Conv2d(width, width, 3, padding=1, bias=False),
            nn.BatchNorm2d(width),
        )

    def forward(self, data: torch.Tensor) -> torch.Tensor:
        return functional.relu(data + self.branch(data))


def network(residual: bool) -> nn.Sequential:
    layers = []
    for a, b in [(1, 32), (32, 64), (64, 96)]:
        layers.append(
            nn.Sequential(
                nn.Conv2d(a, b, 3, padding=1, bias=False),
                nn.BatchNorm2d(b),
                nn.ReLU(),
                nn.MaxPool2d(2),
                Residual(b) if residual else nn.Identity(),
            )
        )
    layers.append(
        nn.Sequential(
            nn.Flatten(), nn.Dropout(0.25), nn.Linear(96 * 3 * 3, 10)
        )
    )
    return nn.Sequential(*layers).to(device, memory_format=torch.channels_last)


def augment(batch: torch.Tensor, level: int) -> torch.Tensor:
    if not level:
        return batch
    n = len(batch)
    flip = torch.rand(n, 1, 1, 1, device=device) < 0.5
    batch = torch.where(flip, batch.flip(-1), batch)
    if level >= 2:
        # Independent translations up to 2 pixels on each axis.
        theta = torch.eye(2, 3, device=device).repeat(n, 1, 1)
        theta[:, :, 2].uniform_(-2 / 14, 2 / 14)
        grid = functional.affine_grid(theta, batch.shape, align_corners=False)
        batch = functional.grid_sample(batch, grid, align_corners=False)
    if level >= 3:
        delta = torch.rand(n, 1, 1, 1, device=device) * 0.3 + 0.85
        batch = (batch * delta).clamp(0, 1)
    return batch


@torch.no_grad()
def predict(net: nn.Sequential, data: torch.Tensor) -> torch.Tensor:
    net.eval()
    return torch.cat([net(batch) for batch in data.split(512)]).softmax(1)


def fit(
    net: nn.Sequential,
    labeled: Batch,
    valid: Batch,
    stages: list[tuple[int, int, int]],
    history: list[Row],
    arch: str,
    run: str,
    seed: int,
    extra: Batch | None = None,
) -> float:
    xl, y = labeled
    xv, yv = valid
    epoch = 0 if run == "base" else base_stages[0][2]
    # Earlier blocks start at a smaller learning rate during fine-tuning.
    optimizer = torch.optim.AdamW(
        [
            {"params": block.parameters(), "lr": 0.002 * 0.65 ** (3 - i)}
            for i, block in enumerate(net)
        ]
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=1,
        threshold=0.001,
        threshold_mode="abs",
    )
    best = -1
    for level, unfrozen, epochs in stages:
        for i, block in enumerate(net):
            block.requires_grad_(i >= 4 - unfrozen)
        for _ in range(epochs):
            epoch += 1
            net.train()
            for block in list(net)[: 4 - unfrozen]:
                block.eval()  # Keep frozen BatchNorm statistics fixed.
            total = 0
            for ids in torch.randperm(len(y), device=device).split(192):
                bx, by = xl[ids], y[ids]
                if extra is not None:
                    data, targets = extra
                    ii = torch.randint(
                        len(targets), (len(ids) // 2,), device=device
                    )
                    bx = torch.cat((bx, data[ii]))
                    by = torch.cat((by, targets[ii]))
                optimizer.zero_grad(set_to_none=True)
                loss = functional.cross_entropy(net(augment(bx, level)), by)
                loss.backward()
                optimizer.step()
                total += loss.detach() * len(ids)
            acc = (predict(net, xv).argmax(1) == yv).float().mean().item()
            history.append(
                dict(
                    model=arch,
                    run=run,
                    seed=seed,
                    epoch=epoch,
                    level=level,
                    active_blocks=unfrozen,
                    loss=total.item() / len(y),
                    val_acc=acc,
                    **{
                        f"lr_{i}": g["lr"] if i >= 4 - unfrozen else 0
                        for i, g in enumerate(optimizer.param_groups)
                    },
                )
            )
            if acc > best:
                best, state = acc, copy.deepcopy(net.state_dict())
            scheduler.step(acc)
    net.load_state_dict(state)
    return best


def plot_results(epochs: pd.DataFrame, outputs: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11, 6), sharex=True, sharey="row")
    for col, arch in enumerate(architectures):
        axes[0, col].set_title(arch)
        axes[1, col].set_xlabel("Эпоха")
        for run, group in epochs[epochs.model == arch].groupby("run"):
            means = group.groupby("epoch")[["val_acc", "loss"]].mean()
            for ax, metric in zip(axes[:, col], means):
                ax.plot(means.index, means[metric], ".-", label=run)
        for ax in axes[:, col]:
            for pos in [8.5, 10.5, 13.5, 17.5]:
                ax.axvline(pos, color="grey", ls=":", alpha=0.5)
            ax.legend()
    axes[0, 0].set_ylabel("Accuracy на валидации")
    axes[1, 0].set_ylabel("Потери на обучении")
    fig.tight_layout()
    fig.savefig(out / "training.svg", metadata={"Date": None})

    fig, grid = plt.subplots(2, 3, figsize=(11, 7), layout="constrained")
    for row, arch in enumerate(architectures):
        for col, run in enumerate(("base", "control", "pseudo")):
            # Combine the same test set across seeds, then normalize by class.
            pred = np.concatenate(
                [outputs[f"{arch}_{seed}_{run}"] for seed in seeds]
            )
            matrix = confusion_matrix(
                np.tile(outputs.gold, len(seeds)), pred, normalize="true"
            )
            ax = grid[row, col]
            image = ax.pcolormesh(
                np.arange(11) - 0.5,
                np.arange(11) - 0.5,
                matrix,
                vmin=0,
                vmax=1,
                cmap="Blues",
            )
            ax.invert_yaxis()
            ax.set(title=f"{arch} · {run}", xticks=range(10), yticks=range(10))
    fig.supxlabel("Предсказанный класс")
    fig.supylabel("Истинный класс")
    scale = fig.colorbar(image, ax=grid, label="Доля ответов")
    scale.solids.set_rasterized(False)
    fig.savefig(out / "confusion.svg", metadata={"Date": None})


def plot_pseudo_labels(sweep: pd.DataFrame) -> None:
    fig, (coverage, accuracy) = plt.subplots(1, 2, figsize=(10, 4))
    for arch, group in sweep.groupby("model"):
        counts = group.groupby("threshold")[
            ["accepted", "correct", "total"]
        ].sum()
        ticks = [f"{value:.0%}" for value in counts.index]
        coverage.plot(
            ticks, 100 * counts.accepted / counts.total, "o-", label=arch
        )
        accuracy.plot(
            ticks, 100 * counts.correct / counts.accepted, "o-", label=arch
        )
    coverage.set_title("Охват скрытой выборки, %")
    accuracy.set_title("Верные среди отобранных меток, %")
    for ax in (coverage, accuracy):
        ax.axvline(f"{threshold:.0%}", color="grey", ls="--")
        ax.set_xlabel("Порог уверенности")
        ax.grid(axis="y", alpha=0.25)
        ax.legend()
    fig.tight_layout()
    fig.savefig(out / "pseudo.svg", metadata={"Date": None})


def audit_pseudo_labels(
    hidden: torch.Tensor,
    outputs: dict[tuple[str, int], Batch],
) -> None:
    # Reveal targets only after model selection and all training runs.
    gold = FashionMNIST(cache, train=True).targets[hidden].numpy()
    rows: list[Row] = []
    counts: list[Row] = []
    for (arch, seed), (confidence, labels) in outputs.items():
        pred = labels.numpy()
        for cutoff in (0.0, 0.5, 0.7, 0.8, 0.9, threshold, 0.97, 0.99):
            keep = (confidence >= cutoff).numpy()
            rows.append(
                {
                    "model": arch,
                    "seed": seed,
                    "threshold": cutoff,
                    "total": len(gold),
                    "accepted": int(keep.sum()),
                    "correct": int((gold[keep] == pred[keep]).sum()),
                    "mean_confidence": confidence[keep].double().mean().item(),
                }
            )

        keep = (confidence >= threshold).numpy()
        full = confusion_matrix(gold, pred, labels=range(10))
        selected = confusion_matrix(gold[keep], pred[keep], labels=range(10))
        for i, j in np.ndindex(full.shape):
            counts.append(
                {
                    "model": arch,
                    "seed": seed,
                    "gold": i,
                    "pred": j,
                    "total": full[i, j],
                    "accepted": selected[i, j],
                }
            )

    sweep = pd.DataFrame(rows)
    sweep["coverage"] = sweep.accepted / sweep.total
    sweep["accuracy"] = sweep.correct / sweep.accepted
    sweep.to_csv(out / "pseudo_thresholds.csv", index=False)
    classes = pd.DataFrame(counts)
    classes.to_csv(out / "pseudo_confusion.csv", index=False)
    plot_pseudo_labels(sweep)


def main() -> None:
    labeled, valid, (xu, hidden), (xt, targets) = load_data()
    pseudo: dict[tuple[str, int], Batch] = {}
    history: list[Row] = []
    results: list[Row] = []
    predictions = {"gold": targets.numpy()}
    for seed in seeds:
        for arch in architectures:
            torch.manual_seed(seed)
            base = network(arch == "ResNet")
            base_score = fit(
                base, labeled, valid, base_stages, history, arch, "base", seed
            )
            confidence, labels = predict(base, xu).max(1)
            mask = confidence >= threshold
            pseudo[arch, seed] = confidence.cpu(), labels.cpu()
            assert mask.any()
            # Match the pseudo batch size by resampling gold labels.
            models = [("base", base, base_score)]
            for run, extra in [
                ("control", labeled),
                ("pseudo", (xu[mask], labels[mask])),
            ]:
                torch.manual_seed(seed + 31)
                net = copy.deepcopy(base)
                score = fit(
                    net,
                    labeled,
                    valid,
                    tuning_stages,
                    history,
                    arch,
                    run,
                    seed,
                    extra,
                )
                models.append((run, net, score))
            for run, net, score in models:
                pred = predict(net, xt).argmax(1).cpu()
                predictions[f"{arch}_{seed}_{run}"] = pred.numpy()
                test_acc = (pred == targets).double().mean().item()
                results.append(
                    {
                        "model": arch,
                        "run": run,
                        "seed": seed,
                        "parameters": sum(p.numel() for p in net.parameters()),
                        "pseudo_count": mask.sum().item()
                        if run == "pseudo"
                        else 0,
                        "val_acc": score,
                        "test_acc": test_acc,
                    }
                )

    epochs = pd.DataFrame(history)
    epochs.to_csv(out / "epochs.csv", index=False)
    scores = pd.DataFrame(results)
    scores.to_csv(out / "results.csv", index=False)
    outputs = pd.DataFrame(predictions)
    outputs.to_csv(out / "predictions.csv", index=False)
    plot_results(epochs, outputs)
    audit_pseudo_labels(hidden, pseudo)
    print(scores.groupby(["model", "run"]).test_acc.agg(["mean", "std"]))


if __name__ == "__main__":
    main()
