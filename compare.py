"""A paired optimizer experiment with a validation-only learning rate search."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean, stdev

import numpy as np
import sklearn
from sklearn.model_selection import train_test_split
from src.mlp import MLP, calculate_accuracy, calculate_loss, load_dataset

RATES = {"sgd": [0.01, 0.05, 0.1], "adam": [0.0003, 0.001, 0.003]}
SEEDS = (7, 42, 123)
EPOCHS, WIDTH, BATCH = 20, 64, 64


def partitions(data=None):
    if data is None:
        from sklearn.datasets import load_digits
        x, y = load_digits(return_X_y=True)
        x = x / 16.0
        x, xt, y, yt = train_test_split(x, y, test_size=.2, stratify=y, random_state=19)
        frac = .25
    else:
        x, y, labels = load_dataset(str(data / "seg_train"), img_size=32, limit_per_class=100000)
        xt, yt, test_labels = load_dataset(str(data / "seg_test"), img_size=32, limit_per_class=100000)
        if labels != test_labels or len(labels) != 6 or set(y) != set(yt) or len(set(y)) != 6:
            raise ValueError("Expected the same six nonempty class folders in each split")
        frac = .2
    xa, xv, ya, yv = train_test_split(x, y, test_size=frac, stratify=y, random_state=23)
    splits = [(xa, ya), (xv, yv), (xt, yt)]
    seen = set()
    for images, _ in splits:
        keys = {hashlib.sha256(im.tobytes()).digest() for im in images}
        if seen & keys:
            raise ValueError("Identical processed images cross partitions. Group duplicates first.")
        seen.update(keys)
    return splits


def fit(train, val, seed, method, rate):
    x, y = train
    model = MLP(x.shape[1], WIDTH, len(np.unique(y)), seed=seed)
    order = np.random.default_rng(seed + 1000)
    history = []
    for _ in range(EPOCHS):
        indices = order.permutation(len(y))
        for start in range(0, len(y), BATCH):
            idx = indices[start:start+BATCH]
            model.forward(x[idx])
            model.backward(x[idx], y[idx], rate, optimizer=method)
        history.append(float(calculate_loss(model, *val)))
    if not np.isfinite(history).all():
        raise ValueError("Nonfinite validation loss")
    return model, history


def compare(data=None):
    train, val, test = partitions(data)
    result = dict(dataset="digits" if data is None else "intel-32px",
                  split_sizes=[len(s[0]) for s in (train, val, test)],
                  numpy=np.__version__, sklearn=sklearn.__version__,
                  seeds=SEEDS, epochs=EPOCHS, width=WIDTH, batch=BATCH, methods={})
    for method, rates in RATES.items():
        losses = {}
        for rate in rates:
            losses[rate] = mean(fit(train, val, s, method, rate)[1][-1] for s in SEEDS)
        result["methods"][method] = dict(validation_by_lr=losses, rate=min(losses, key=losses.get))
    # Freeze both choices before accessing held-out performance. Refit deterministically.
    for method, record in result["methods"].items():
        models = [fit(train, val, s, method, record["rate"]) for s in SEEDS]
        scores = [float(calculate_accuracy(model, *test)) for model, _ in models]
        record.update(test_accuracy=scores, mean=mean(scores), sample_sd=stdev(scores),
                      validation_curve=np.mean([h for _, h in models], axis=0).tolist())
    return result


def save(result, folder):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    folder.mkdir(exist_ok=True, parents=True)
    base = folder / result["dataset"]
    base.with_suffix(".json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    fig, ax = plt.subplots(figsize=(7, 4))
    for name, record in result["methods"].items():
        ax.plot(range(1, EPOCHS+1), record["validation_curve"],
                label=f'{name.upper()}  lr={record["rate"]}', linestyle="-" if name=="adam" else "--")
    ax.set(xlabel="Epoch", ylabel="Mean validation cross-entropy",
           title=f'{result["dataset"]}  /  Matched MLPs, {len(SEEDS)} seeds', xticks=[1,5,10,15,20])
    ax.legend()
    fig.tight_layout()
    fig.savefig(base.with_suffix(".png"), dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--intel", type=Path, help="Local folder with seg_train and seg_test")
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    metrics = compare(args.intel)
    save(metrics, args.out)
    for name, row in metrics["methods"].items():
        print(name, row["rate"], row["test_accuracy"], row["mean"], row["sample_sd"])
