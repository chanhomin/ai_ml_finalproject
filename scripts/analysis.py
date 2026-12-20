"""
analysis.py
p3(검증 진단), p4(테스트 평가)가 함께 쓰는 분석·시각화 함수. 직접 실행하지 않는다.

  load_split        데이터셋 한 분할(X, y, meta) 읽기
  add_predictions   구간 예측 결과를 meta 표에 붙이기
  video_level       구간 확률을 영상마다 평균해서 영상 하나의 판정 만들기
  confusion / plot_confusion   혼동 행렬 (행 = 정답, 열 = 예측)
  confused_pairs    가장 많이 헷갈린 (정답, 예측) 쌍
  group_accuracy    조건별 정확도 (클래스, 세션, 각도, 사람, 손 검출률)
  plot_curves       학습 곡선 (시드별)
  mean_std          시드 여러 개의 평균과 표준편차
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                      # 창을 띄우지 않고 파일로만 저장
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd

# 그래프 색: 학습 = 파랑, 검증 = 주황. 혼동 행렬은 파랑 한 가지의 밝기로 비율을 나타낸다
TRAIN_COLOR = "#257de0"
VAL_COLOR = "#f47230"
TEXT_COLOR = "#191919"
MUTED_COLOR = "#666666"
GRID_COLOR = "#e5e5e5"
BLUES = LinearSegmentedColormap.from_list(
    "seq_blue", ["#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])

DETECTION_BINS = [0, 50, 80, 95, 100.01]
DETECTION_LABELS = ["<50%", "50-80%", "80-95%", "95-100%"]


# ---------------------------------------------------------------- 데이터

def load_split(dataset_dir, split):
    """X (N,L,F), y (N,), meta 표. 그 분할이 없으면 None"""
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
    """meta 표에 예측, 확신도(가장 높은 확률), 맞았는지, 클래스별 확률을 붙인다"""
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
    """영상마다 구간 확률을 평균해 가장 높은 클래스로 판정한다 (다수결보다 확신도까지 반영)"""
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


# ---------------------------------------------------------------- 혼동 행렬

def confusion(y_true, y_pred, n):
    cm = np.zeros((n, n), dtype=int)
    np.add.at(cm, (np.asarray(y_true), np.asarray(y_pred)), 1)
    return cm


def per_class_accuracy(cm):
    """클래스별 정확도(재현율) = 대각선 / 행의 합"""
    rows = cm.sum(axis=1)
    return np.divide(np.diag(cm), rows, out=np.full(len(cm), np.nan), where=rows > 0)


def confused_pairs(cm, classes, top=3):
    """대각선 밖에서 많이 틀린 (정답 -> 예측) 쌍. 방향을 구별한다"""
    pairs = []
    rows = cm.sum(axis=1)
    for i in range(len(cm)):
        for j in range(len(cm)):
            if i != j and cm[i, j] > 0:
                pairs.append({"true": classes[i], "pred": classes[j], "count": int(cm[i, j]),
                              "rate_%": round(cm[i, j] / rows[i] * 100, 1)})
    return sorted(pairs, key=lambda p: -p["count"])[:top]


def plot_confusion(cm, classes, path, title):
    """칸 색 = 그 행(정답)에서 차지하는 비율, 글자 = 개수와 비율"""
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


# ---------------------------------------------------------------- 조건별 정확도

def group_accuracy(pred_df, columns=("true", "session", "angle", "person")):
    """
    조건마다 구간 수와 정확도. 손 검출률(두 손 모두 잡힌 프레임 비율) 구간도 함께 본다.
    pred_df에 시드 여러 개의 예측이 이어 붙어 있으면, 정확도는 시드 평균과 같다 (시드마다 같은 구간이므로).
    """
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


# ---------------------------------------------------------------- 학습 곡선

def plot_curves(histories, path, title, mark_best=True):
    """
    histories: {시드: DataFrame(epoch, train_loss, val_loss, train_acc, val_acc)}
    손실과 정확도는 단위가 달라서 그래프를 따로 그린다. 점 = 시드마다 저장한 epoch(검증 정확도 최고)
    mark_best=False: 점을 찍지 않는다 (교차 검증은 epoch를 고르지 않고 마지막 epoch로 평가하므로)
    """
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


# ---------------------------------------------------------------- 통계

def mean_std(values):
    """평균과 표본 표준편차 (값이 1개면 표준편차 0)"""
    v = np.asarray([x for x in values if x is not None and not np.isnan(x)], dtype=float)
    if len(v) == 0:
        return np.nan, np.nan
    return float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0


def fmt(mean, std, digits=1):
    """퍼센트 표시: 85.3 ± 2.1"""
    return "-" if np.isnan(mean) else f"{mean:.{digits}f} ± {std:.{digits}f}"
