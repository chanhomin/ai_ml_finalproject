import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd

TRAIN_COLOR = "#257de0"
VAL_COLOR = "#f47230"
TEXT_COLOR = "#191919"
MUTED_COLOR = "#666666"
GRID_COLOR = "#e5e5e5"
BLUES = LinearSegmentedColormap.from_list(
    "seq_blue", ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])

DETECTION_BINS = [0, 50, 80, 95, 100.01]
DETECTION_LABELS = ["<50%", "50-80%", "80-95%", "95-100%"]


def load_split(dataset_dir, split):
    dataset_dir = Path(dataset_dir)
    path = dataset_dir / f"X_{split}.npy"
    if not path.exists():
        return None
    X = np.load(path)
    y = np.load(dataset_dir / f"y_{split}.npy")
    meta = pd.read_csv(dataset_dir / f"meta_{split}.csv", encoding="utf-8-sig")
    return X, y, meta


def load_config(dataset_dir):
    with open(Path(dataset_dir) / "config.json", encoding="utf-8") as f:
        return json.load(f)


def add_predictions(meta, probs, classes):
    df = meta.copy()
    df["true"] = [classes[i] for i in df["y"]]
    df["pred_idx"] = probs.argmax(axis=1)
    df["pred"] = [classes[i] for i in df["pred_idx"]]
    df["confidence"] = probs.max(axis=1).round(4)
    df["correct"] = df["pred_idx"] == df["y"]
    for c, cls in enumerate(classes):
        df[f"p_{cls}"] = probs[:, c].round(4)
    return df


def video_level(pred_df, classes):
    prob_cols = [f"p_{c}" for c in classes]
    keys = ["video", "y", "true"] + [k for k in ("session", "angle", "person") if k in pred_df]
    g = pred_df.groupby(keys, sort=False)
    vdf = g[prob_cols].mean().reset_index()
    vdf["windows"] = g.size().values
    vdf["window_acc"] = g["correct"].mean().values.round(3)
    probs = vdf[prob_cols].to_numpy()
    vdf["pred_idx"] = probs.argmax(axis=1)
    vdf["pred"] = [classes[i] for i in vdf["pred_idx"]]
    vdf["confidence"] = probs.max(axis=1).round(4)
    vdf["correct"] = vdf["pred_idx"] == vdf["y"]
    return vdf


def confusion(y_true, y_pred, n):
    cm = np.zeros((n, n), dtype=int)
    np.add.at(cm, (np.asarray(y_true), np.asarray(y_pred)), 1)
    return cm


def per_class_accuracy(cm):
    rows = cm.sum(axis=1)
    return np.divide(np.diag(cm), rows, out=np.full(len(cm), np.nan), where=rows > 0)


def confused_pairs(cm, classes, top=3):
    pairs = []
    rows = cm.sum(axis=1)
    for i in range(len(cm)):
        for j in range(len(cm)):
            if i != j and cm[i, j] > 0:
                pairs.append({"true": classes[i], "pred": classes[j], "count": int(cm[i, j]),
                              "rate_%": round(cm[i, j] / rows[i] * 100, 1)})
    return sorted(pairs, key=lambda p: -p["count"])[:top]


def plot_confusion(cm, classes, path, title):
    rows = cm.sum(axis=1, keepdims=True)
    rate = np.divide(cm, rows, out=np.zeros_like(cm, dtype=float), where=rows > 0)
    fig, ax = plt.subplots(figsize=(1.3 * len(classes) + 1.8, 1.2 * len(classes) + 1.4))
    ax.imshow(rate, cmap=BLUES, vmin=0, vmax=1)
    for i in range(len(classes)):
        for j in range(len(classes)):
            color = "white" if rate[i, j] > 0.55 else TEXT_COLOR
            ax.text(j, i, f"{cm[i, j]}\n{rate[i, j] * 100:.0f}%", ha="center", va="center",
                    fontsize=10, color=color)
    ax.set_xticks(range(len(classes)), classes)
    ax.set_yticks(range(len(classes)), classes)
    ax.set_xlabel("Predicted", color=MUTED_COLOR)
    ax.set_ylabel("True", color=MUTED_COLOR)
    acc = np.trace(cm) / max(cm.sum(), 1)
    ax.set_title(f"{title}\naccuracy {acc * 100:.1f}% (n={cm.sum()})", fontsize=11, color=TEXT_COLOR)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(length=0, colors=TEXT_COLOR)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def group_accuracy(pred_df, columns=("true", "session", "angle", "person")):
    df = pred_df.copy()
    rows = []
    if "both_hands_%" in df:
        df["both_hands_bin"] = pd.cut(df["both_hands_%"], DETECTION_BINS, labels=DETECTION_LABELS, right=False)
        columns = tuple(columns) + ("both_hands_bin",)
    n_seeds = df["seed"].nunique() if "seed" in df else 1
    for col in columns:
        if col not in df:
            continue
        for value, g in df.groupby(col, observed=True, sort=True):
            rows.append({"group": col, "value": str(value), "windows": len(g) // n_seeds,
                         "accuracy_%": round(g["correct"].mean() * 100, 1),
                         "mean_confidence": round(g["confidence"].mean(), 3)})
    return pd.DataFrame(rows)


def plot_curves(histories, path, title, mark_best=True):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for metric, ax, ylabel in [("loss", axes[0], "Cross-entropy loss"), ("acc", axes[1], "Accuracy (%)")]:
        scale = 100 if metric == "acc" else 1
        for k, (seed, h) in enumerate(histories.items()):
            alpha = 1.0 if k == 0 else 0.45
            ax.plot(h["epoch"], h[f"train_{metric}"] * scale, color=TRAIN_COLOR, lw=2, alpha=alpha,
                    label="train" if k == 0 else None)
            ax.plot(h["epoch"], h[f"val_{metric}"] * scale, color=VAL_COLOR, lw=2, alpha=alpha,
                    label="val" if k == 0 else None)
            if metric == "acc" and mark_best:
                best = h.loc[h["val_acc"].idxmax()]
                ax.plot(best["epoch"], best["val_acc"] * scale, "o", ms=8, color=VAL_COLOR,
                        markeredgecolor="white", markeredgewidth=2, alpha=alpha,
                        label="saved epoch (best val)" if k == 0 else None)
        ax.set_xlabel("Epoch", color=MUTED_COLOR)
        ax.set_ylabel(ylabel, color=MUTED_COLOR)
        ax.grid(color=GRID_COLOR, lw=1)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID_COLOR)
        ax.tick_params(colors=MUTED_COLOR)
        ax.legend(frameon=False, labelcolor=TEXT_COLOR)
    seeds = ", ".join(str(s) for s in histories)
    fig.suptitle(f"{title}  (seeds {seeds}; faded lines = other seeds)", fontsize=11, color=TEXT_COLOR)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def mean_std(values):
    v = np.asarray([x for x in values if x is not None and not np.isnan(x)], dtype=float)
    if len(v) == 0:
        return np.nan, np.nan
    return float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0


def fmt(mean, std, digits=1):
    return "-" if np.isnan(mean) else f"{mean:.{digits}f} ± {std:.{digits}f}"
