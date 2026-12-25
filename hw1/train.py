"""Semi-supervised Fashion-MNIST. Run from the repository root."""

import copy
import hashlib
from pathlib import Path
from urllib.request import urlretrieve

import matplotlib.pyplot as plt
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.datasets import FashionMNIST

out = Path(__file__).parent
device = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(42)
torch.backends.cudnn.deterministic = True
torch.set_float32_matmul_precision("high")

raw = Path(".data/FashionMNIST/raw")
raw.mkdir(parents=True, exist_ok=True)
for name, checksum in FashionMNIST.resources:
    path = raw / name
    if not path.exists():
        urlretrieve(
            "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/" + name,
            path,
        )
    if hashlib.md5(path.read_bytes()).hexdigest() != checksum:
        raise ValueError(f"Bad checksum: {path}")
train = FashionMNIST(".data", download=True)
test = FashionMNIST(".data", train=False, download=True)


def images(dataset):
    return dataset.data.to(device).float().unsqueeze(1) / 255


x, xt = images(train), images(test)
labeled, valid, hidden = torch.randperm(len(x)).split([12000, 6000, 42000])
y = train.targets[labeled].to(device)
yv = train.targets[valid].to(device)
xl, xv, xu = x[labeled], x[valid], x[hidden]


class Residual(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.branch = nn.Sequential(
            nn.Conv2d(width, width, 3, padding=1, bias=False),
            nn.BatchNorm2d(width),
            nn.ReLU(),
            nn.Conv2d(width, width, 3, padding=1, bias=False),
            nn.BatchNorm2d(width),
        )

    def forward(self, data):
        return F.relu(data + self.branch(data))


def network(residual):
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
    layers.append(nn.Sequential(nn.Flatten(), nn.Dropout(0.25), nn.Linear(96 * 3 * 3, 10)))
    return nn.Sequential(*layers).to(device, memory_format=torch.channels_last)


def augment(batch, level):
    if not level:
        return batch
    n = len(batch)
    flip = torch.rand(n, 1, 1, 1, device=device) < 0.5
    batch = torch.where(flip, batch.flip(-1), batch)
    if level >= 2:
        # Independent translations up to 2 pixels on each axis.
        theta = torch.eye(2, 3, device=device).repeat(n, 1, 1)
        theta[:, :, 2].uniform_(-2 / 14, 2 / 14)
        grid = F.affine_grid(theta, batch.shape, align_corners=False)
        batch = F.grid_sample(batch, grid, align_corners=False)
    if level >= 3:
        delta = torch.rand(n, 1, 1, 1, device=device) * 0.3 + 0.85
        batch = (batch * delta).clamp(0, 1)
    return batch


@torch.no_grad()
def predict(net, data):
    net.eval()
    return torch.cat([net(batch) for batch in data.split(512)]).softmax(1)


def fit(net, arch, run, stages, extra=None):
    epoch = 0 if run == "base" else 8
    optimizer = torch.optim.AdamW(
        [{"params": block.parameters(), "lr": 0.002 * 0.65 ** (3 - i)} for i, block in enumerate(net)]
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=1, threshold=0.001, threshold_mode="abs"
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
                    ii = torch.randint(len(targets), (len(ids) // 2,), device=device)
                    bx = torch.cat((bx, data[ii]))
                    by = torch.cat((by, targets[ii]))
                optimizer.zero_grad(set_to_none=True)
                loss = F.cross_entropy(net(augment(bx, level)), by)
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
            print(arch, run, level, unfrozen, round(acc, 4), flush=True)
    net.load_state_dict(state)
    return best


history, results = [], []
predictions = {"gold": test.targets.numpy()}
architectures = ["CNN", "ResNet"]
for seed in (42, 43, 44):
    for arch in architectures:
        torch.manual_seed(seed)
        base = network(arch == "ResNet")
        base_score = fit(base, arch, "base", [(0, 4, 8)])
        confidence, labels = predict(base, xu).max(1)
        mask = confidence >= 0.95
        assert mask.any()
        # Control replaces pseudo-examples by equally many resampled gold examples.
        models = [("base", base, base_score)]
        for run, extra in [("control", (xl, y)), ("pseudo", (xu[mask], labels[mask]))]:
            torch.manual_seed(seed + 31)
            net = copy.deepcopy(base)
            score = fit(net, arch, run, [(1, 1, 2), (1, 2, 3), (2, 3, 4), (3, 4, 7)], extra)
            models.append((run, net, score))
        for run, net, score in models:
            pred = predict(net, xt).argmax(1).cpu()
            predictions[f"{arch}_{seed}_{run}"] = pred.numpy()
            test_acc = (pred == test.targets).double().mean().item()
            results.append(
                {
                    "model": arch,
                    "run": run,
                    "seed": seed,
                    "parameters": sum(p.numel() for p in net.parameters()),
                    "pseudo_count": mask.sum().item() if run == "pseudo" else 0,
                    "val_acc": score,
                    "test_acc": test_acc,
                }
            )

epochs = pd.DataFrame(history)
epochs.to_csv(out / "epochs.csv", index=False)
pd.DataFrame(results).to_csv(out / "results.csv", index=False)
pd.DataFrame(predictions).to_csv(out / "predictions.csv", index=False)
fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
for ax, arch in zip(axes, architectures):
    for run, group in epochs[epochs.model == arch].groupby("run"):
        vals = group.groupby("epoch").val_acc.mean()
        ax.plot(vals.index, vals, ".-", label=run)
    for pos in [8.5, 10.5, 13.5, 17.5]:
        ax.axvline(pos, color="grey", ls=":", alpha=0.5)
    ax.set(title=arch, xlabel="Эпоха")
    ax.legend()
axes[0].set_ylabel("Accuracy на валидации")
fig.tight_layout()
fig.savefig(out / "training.png", dpi=155)
print(pd.DataFrame(results))
