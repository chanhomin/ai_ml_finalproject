"""
p3_train_mlp.py
베이스라인 MLP를 시드 여러 개로 학습하고, 검증 세트로 진단한다. (실행 순서: p1 -> p1_2 -> p2 -> p3 -> p4)

입력:  data/dataset/<데이터셋 이름>/    (p2 출력. 테스트 세트는 읽지 않는다. 테스트는 p4에서 마지막에 한 번만)
출력:  results/runs/<실행 이름>/
         seed42/best.pth               검증 정확도가 가장 높았던 epoch의 모델 (p4, p5가 쓴다)
         seed42/history.csv            epoch마다 학습·검증 손실과 정확도
         seed42/val_predictions.csv    검증 구간마다 정답, 예측, 확신도, 클래스별 확률
         (seed43, seed44도 같음)
         curves.png                    학습 곡선 (시드별)
         val_confusion_window.png      검증 혼동 행렬, 구간 단위 (첫 번째 시드의 모델)
         val_confusion_video.png       검증 혼동 행렬, 영상 단위 (구간 확률을 영상마다 평균)
         val_videos.csv                검증 영상마다 판정 (첫 번째 시드)
         val_groups.csv                조건별 검증 정확도: 클래스, 세션, 각도, 사람, 두 손 검출률 (시드 평균)
         seeds.csv, summary.json       시드마다의 결과와 평균 ± 표준편차
       results/experiments.csv 에 한 줄 추가 (실험 표와 비교 실험 표의 원본)

베이스라인 설정 (제공된 코드와 같다)
  Flatten -> Linear(L x F, 128) -> ReLU -> Linear(128, 64) -> ReLU -> Linear(64, 클래스 수)
  Cross-Entropy, Adam 학습률 0.001, 배치 16, 30 epoch
바꾼 점
  - 입력 크기와 클래스 수를 데이터셋에서 읽는다 (원래는 30 x 99, 2클래스로 고정)
  - 마지막 epoch가 아니라 검증 정확도가 가장 높았던 epoch의 모델을 저장한다
  - 같은 설정을 시드 3개로 학습해 평균 ± 표준편차를 낸다 (차이가 우연인지 구별하려고)
  - 기본 장치는 CPU. 작은 모델이라 충분히 빠르고, CPU에서는 같은 시드면 결과가 똑같이 나온다

다른 모델: --model cnn (시간축 1D-CNN, ActionCNN 설명 참고)
          --model gru (프레임을 순서대로 읽는 GRU, ActionGRU 설명 참고)
  베이스라인 결과에서 진단(예: 과적합, 시간 순서를 못 봄, 반복 동작이 약함)이 나온 뒤에 바꿔 본다.
  처음부터 쓰면 "왜 이 모델인가"에 답할 근거가 없다. 같은 진단에 답하는 두 구조(CNN, GRU)를
  같은 조건으로 비교하고 더 나은 쪽을 고르면, 그 비교가 "왜 골랐나"의 근거가 된다.

교차 검증 (--cv): 영상 하나씩 빼기 (leave-one-video-out)
  왜: 기본 분할은 클래스마다 검증 영상이 1개라서 클래스별 정확도가 곧 영상 하나의 결과다.
      mlp_base에서 시드를 바꿔도 영상 단위 정확도는 75%로 같았다. 결과를 크게 바꾸는 것은 시드보다
      어느 영상이 검증에 들어갔는지다. 영상 4개로는 모델·설정 비교의 차이가 우연인지 알 수 없다.
  방법: 학습·검증 영상(세션 A, B) 전체에서 영상 하나를 빼 두고 나머지로 학습한 뒤, 빼 둔 영상의 구간을 예측한다.
        영상 수만큼(겹 = 영상 수) 반복하면 모든 영상이 한 번씩, 학습에 쓰이지 않은 상태로 평가된다.
        테스트(세션 C)는 여기서도 읽지 않는다.
  - 정규화: 겹마다 그 겹의 학습 구간으로 평균·표준편차를 다시 구한다 (빼 둔 영상의 값이 섞이지 않게).
    p2가 저장한 X를 norm_stats로 정규화 전 값으로 되돌린 뒤 다시 정규화한다.
  - epoch: 빼 둔 영상의 정확도로 epoch를 고르면 평가할 영상을 보고 모델을 고르는 셈이다.
    그래서 정해 둔 epoch(--epochs)까지 학습한 마지막 모델로 평가한다.
  - 지표 (겹을 모두 합쳐서, 시드마다 구한 뒤 평균 ± 표준편차)
      구간 단위 정확도
      클래스 평균 정확도: 클래스마다 정확도를 구해 평균. 구간이 많은 클래스(썰기)에 끌려가지 않는다
      영상 단위 정확도: 영상마다 구간 확률을 평균해 판정. 몇 개 중 몇 개를 맞혔는지
  - 모델은 저장하지 않는다 (평가와 비교용). p4에 쓸 모델은 --final로 만든다.
  출력: results/runs/<모델>_<데이터셋>_cv/
         cv_predictions.csv         빼 둔 영상의 구간마다 예측 (시드별, fold = 몇 번째 겹)
         cv_videos.csv              영상마다 판정 (시드들의 확률 평균), 맞힌 시드 수, 손 검출률
         cv_history.csv             겹·시드·epoch마다 학습 정확도와 빼 둔 영상의 정확도 (기록만, epoch 고르기에는 안 씀)
         cv_curves.png              위 기록을 겹끼리 합친 학습 곡선
         cv_confusion_window.png    혼동 행렬, 구간 단위 (시드를 모두 합침)
         cv_confusion_video.png     혼동 행렬, 영상 단위
         cv_groups.csv, seeds.csv, summary.json
       results/experiments.csv 에 한 줄 추가 (eval 열 = cv, 지표는 cv_로 시작하는 열)

최종 모델 (--final): 교차 검증으로 고른 설정을 학습·검증 영상 전체로 다시 학습한다
  왜: 교차 검증의 모델은 겹마다 영상 하나를 빼고 학습한 것이라 저장하지 않는다. 테스트에는 가진 영상을 모두 배운 모델을 쓴다.
  방법: 교차 검증의 한 겹과 똑같다 (train_fold, --epochs까지 학습한 마지막 모델). 빼 둔 영상이 없는 것만 다르다.
        epoch를 고를 검증 영상이 없으므로, 교차 검증에서 평가한 "정해 둔 epoch" 방법을 그대로 쓴다.
        정규화 통계는 전체 학습 구간으로 다시 구해 모델 파일과 norm_stats.npz에 함께 저장한다 (p4가 테스트 구간에 같은 값을 쓴다).
  출력: results/runs/<모델>_<데이터셋>_final/
         seed42/final.pth, seed42/history.csv  (시드마다)
         norm_stats.npz, seeds.csv, summary.json
       results/experiments.csv 에 한 줄 추가 (eval 열 = final)
  테스트 평가는 p4_evaluate_test.py에서 한 번만 한다.

테스트를 본 뒤 원인을 확인하는 실험 (최종 모델은 바꾸지 않는다, 2026-12-20)
  --dropout P    실험 5 (과적합): 분류층 바로 앞에 dropout P. 0이면(기본) 지금까지와 계산이 똑같다
  --hand-drop P  실험 6 (손 검출 지름길): 학습할 때 두 손이 다 잡힌 구간마다 확률 P로 한 손을 지운다
                 (좌표 0, 검출 표시 0. p4의 손 지우기 시험과 같은 방법). 라벨은 그대로라서
                 "한 손만 남으면 썰기"라는 지름길이 맞지 않게 된다. 0이면(기본) 지우지 않는다
  --cv는 빼 둔 영상에서도 손 지우기 시험을 한다 (cv_shortcut.csv): 썰기가 아닌 구간에서 한 손을 지우면
  썰기로 바뀌는 비율. 테스트를 쓰지 않고 지름길의 크기를 잰다

실행:  python scripts/p3_train_mlp.py --data base --note "베이스라인"
       python scripts/p3_train_mlp.py --data base --cv --note "교차 검증 베이스라인"
       python scripts/p3_train_mlp.py --data base_wrist --model gru --final --note "최종 모델"
       python scripts/p3_train_mlp.py --data base_nofilter --note "비교 B: 떨림 제거 없음"
       python scripts/p3_train_mlp.py --data base --model cnn --note "실험 1: <진단> -> 1D-CNN"
       python scripts/p3_train_mlp.py --data base --model gru --note "실험 1: <진단> -> GRU"
       같은 실행 이름으로 다시 돌리려면 --overwrite (experiments.csv의 예전 줄도 바뀐다)
"""
import argparse
import json
import random
import shutil
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
import analysis as A
from config import DATASET_DIR, EXPERIMENTS_CSV, HAND_SLOTS, ROOT, RUNS_DIR, SEEDS

BATCH_SIZE = 16
EPOCHS = 30
LEARNING_RATE = 0.001

# 손 지우기 시험의 기준 (p4_evaluate_test.py와 같다)
SHORTCUT_CLASS = "slice"     # 지름길로 의심하는 예측 ("한 손만 남으면 썰기")
HAND_PRESENT_PCT = 50.0      # 지울 손이 구간 프레임의 이 % 이상에서 잡힌 구간만 본다


def make_dropout(p):
    """분류층 바로 앞의 dropout (실험 5). 0이면 아무것도 하지 않는 층이라 예전 모델과 계산·저장 형식이 같다"""
    return nn.Dropout(p) if p > 0 else nn.Identity()


class ActionMLP(nn.Module):
    """제공된 베이스라인 MLP와 같은 구조. 입력 크기와 클래스 수만 데이터에서 정한다"""

    def __init__(self, seq_length, num_features, num_classes, dropout=0.0):
        super().__init__()
        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(seq_length * num_features, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes),
        )
        self.drop = make_dropout(dropout)

    def forward(self, x):
        return self.network[-1](self.drop(self.network[:-1](x)))


class ActionCNN(nn.Module):
    """시간축 1D-CNN. 베이스라인을 진단한 뒤 바꿔 볼 후보 (--model cnn)

    MLP는 구간 전체(L x F)를 한 줄로 펼쳐서 보므로, 같은 동작이 몇 프레임 늦게 시작하면
    전혀 다른 입력 자리에 들어간다. 1D-CNN은 작은 창(KERNEL 프레임)을 시간축으로 밀면서
    같은 가중치를 쓰므로, 동작이 구간 어디서 나와도 같은 패턴으로 잡는다. 가중치를 공유해서
    파라미터도 MLP보다 훨씬 적다 (입력 128, 4클래스 기준 61,828개 vs MLP 500,164개).

    (N, L, F) -> Conv1d(F, 64, 5) -> ReLU -> Conv1d(64, 64, 5) -> ReLU -> 시간축 평균 -> Linear(64, 클래스 수)
    - 가장자리를 0으로 채우지 않는다(padding 없음). 0은 "학습 평균 위치, 손 없음"이라는 뜻이 되어 버린다.
      그래서 시간 길이가 30 -> 26 -> 22로 줄고, 그 22개 위치의 특징을 평균한다.
    - 한 출력이 보는 범위는 9프레임(0.3초)이다. 30fps에서 4Hz 칼질 한 번(7.5프레임)이 들어간다.
      젓기 한 바퀴(1Hz면 30프레임)처럼 긴 패턴은 평균 단계에서만 합쳐진다. 젓기가 약하게 나오면
      층을 늘리거나 KERNEL을 키워 보는 범위를 넓히는 것이 다음 후보다.
    - 학습 설정(손실, Adam, 학습률, 배치, epoch, 시드)은 MLP와 같다. 차이가 구조에서만 나오게 하려고.
    - 시간 길이(seq_length)와 상관없이 파라미터 수가 같다 (60프레임 구간에도 그대로 쓸 수 있다).
    """
    CHANNELS = 64
    KERNEL = 5

    def __init__(self, seq_length, num_features, num_classes, dropout=0.0):
        super().__init__()
        min_length = 2 * (self.KERNEL - 1) + 1
        if seq_length < min_length:
            raise ValueError(f"1D-CNN에는 구간이 {min_length}프레임 이상 필요합니다 (지금 {seq_length})")
        self.features = nn.Sequential(
            nn.Conv1d(num_features, self.CHANNELS, self.KERNEL),
            nn.ReLU(),
            nn.Conv1d(self.CHANNELS, self.CHANNELS, self.KERNEL),
            nn.ReLU(),
        )
        self.classifier = nn.Linear(self.CHANNELS, num_classes)
        self.drop = make_dropout(dropout)

    def forward(self, x):
        h = self.features(x.transpose(1, 2))     # Conv1d는 (N, 특징, 시간) 순서를 받는다
        return self.classifier(self.drop(h.mean(dim=2)))    # 시간축 평균 -> (N, 64)


class ActionGRU(nn.Module):
    """GRU (순환 신경망). 베이스라인을 진단한 뒤 바꿔 볼 후보 (--model gru)

    프레임을 1번부터 순서대로 하나씩 읽으며 "기억"(크기 64)을 갱신하고, 마지막 프레임까지 읽은 뒤의
    기억으로 동작을 판정한다. 1D-CNN이 9프레임 창으로 짧은 패턴을 찾는다면, GRU는 구간 전체의
    순서를 본다 (젓기 한 바퀴, 뒤집기의 들기 -> 돌리기 -> 내려놓기).

    (N, L, F) -> GRU(F, 64, 1층) -> 마지막 기억 (N, 64) -> Linear(64, 클래스 수)
    - 파라미터: GRU는 게이트 3개마다 입력용·기억용 가중치와 편향을 가진다.
      3 x (64 x 128 + 64 x 64 + 64 + 64) = 37,248, 여기에 Linear 260 -> 37,508개 (입력 128, 4클래스)
    - 프레임을 하나씩 차례로 처리하므로 MLP, CNN보다 학습이 느리다.
    - 학습 설정(손실, Adam, 학습률, 배치, epoch, 시드)은 MLP, CNN과 같다.
    - 시간 길이(seq_length)와 상관없이 파라미터 수가 같다.
    """
    HIDDEN = 64

    def __init__(self, seq_length, num_features, num_classes, dropout=0.0):
        super().__init__()
        self.gru = nn.GRU(num_features, self.HIDDEN, num_layers=1, batch_first=True)
        self.classifier = nn.Linear(self.HIDDEN, num_classes)
        self.drop = make_dropout(dropout)

    def forward(self, x):
        _, h_last = self.gru(x)                  # h_last: (층 수 1, N, 64), 마지막 프레임까지 읽은 뒤의 기억
        return self.classifier(self.drop(h_last[-1]))


# 진단에 따라 모델을 바꿀 때 여기에 등록한다. 체크포인트에 이름이 저장되므로 p4, p5는 그대로 쓴다
MODELS = {"mlp": ActionMLP, "cnn": ActionCNN, "gru": ActionGRU}


def build_model(name, seq_length, num_features, num_classes, dropout=0.0):
    return MODELS[name](seq_length, num_features, num_classes, dropout)


def load_checkpoint(path, device="cpu"):
    """p4, p5에서 쓰는 모델 불러오기 (dropout은 평가 때 꺼지지만, 저장한 값으로 같은 구조를 만든다)"""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = build_model(ckpt["model"], ckpt["seq_length"], ckpt["num_features"], len(ckpt["classes"]),
                        ckpt.get("dropout", 0.0))
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval(), ckpt


def rel(path):
    try:
        return Path(path).resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def predict(model, X, num_classes, device, batch=256):
    """구간마다 클래스별 확률 (softmax)"""
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), batch):
            logits = model(torch.from_numpy(X[i:i + batch]).to(device))
            out.append(torch.softmax(logits, dim=1).cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, num_classes), np.float32)


def remove_hand(X, slot, n_hands=len(HAND_SLOTS)):
    """정규화된 X에서 한 손을 지운다: 좌표는 0(손이 없을 때 넣는 값과 같음), 검출 표시는 0 (p4와 같은 방법)"""
    X = X.copy()
    n_coords = X.shape[2] - n_hands
    per_hand = n_coords // n_hands
    X[..., slot * per_hand:(slot + 1) * per_hand] = 0.0
    X[..., n_coords + slot] = 0.0
    return X


def make_hand_drop(p, seed, n_hands=len(HAND_SLOTS)):
    """실험 6의 손 지우기 증강. 학습 배치에서 두 손이 다 잡힌 구간(구간 프레임의 절반 이상)마다 확률 p로
    둘 중 한 손을 골라 지운다 (좌표 0, 검출 표시 0). 한 손만 잡힌 구간은 그대로 둔다: 손이 하나도 없는
    구간을 만들지 않고, "한 손만 남은 구간"에 썰기 아닌 라벨이 붙게 하려는 것이다.
    난수는 따로 만든 생성기를 써서, 셔플·가중치 초기화의 난수와 섞이지 않는다"""
    if p <= 0:
        return None
    gen = torch.Generator().manual_seed(10_000 + seed)

    def augment(X):
        n, _, F = X.shape
        n_coords = F - n_hands
        per_hand = n_coords // n_hands
        both = (X[..., n_coords:].mean(dim=1) >= 0.5).all(dim=1)
        drop = (torch.rand(n, generator=gen) < p) & both
        hand = torch.randint(n_hands, (n,), generator=gen)
        if drop.any():
            X = X.clone()
            for h in range(n_hands):
                rows = drop & (hand == h)
                X[rows, :, h * per_hand:(h + 1) * per_hand] = 0.0
                X[rows, :, n_coords + h] = 0.0
        return X

    return augment


def run_epoch(model, loader, criterion, device, optimizer=None, augment=None):
    training = optimizer is not None
    model.train(training)
    total_loss, correct, n = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for X, y in loader:
            if training and augment is not None:
                X = augment(X)
            X, y = X.to(device), y.to(device)
            logits = model(X)
            loss = criterion(logits, y)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(y)
            correct += (logits.argmax(dim=1) == y).sum().item()
            n += len(y)
    return total_loss / n, correct / n


def train_one_seed(seed, data, classes, args, device, seed_dir):
    set_seed(seed)
    X_train, y_train, _ = data["train"]
    X_val, y_val, _ = data["val"]
    train_loader = DataLoader(TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train)),
                              batch_size=args.batch, shuffle=True,
                              generator=torch.Generator().manual_seed(seed))
    val_loader = DataLoader(TensorDataset(torch.from_numpy(X_val), torch.from_numpy(y_val)),
                            batch_size=args.batch)

    model = build_model(args.model, X_train.shape[1], X_train.shape[2], len(classes), args.dropout).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    augment = make_hand_drop(args.hand_drop, seed)

    history, best_acc, best_epoch, best_state = [], -1.0, 0, None
    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = run_epoch(model, train_loader, criterion, device, optimizer, augment)
        val_loss, val_acc = run_epoch(model, val_loader, criterion, device)
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
                        "train_acc": train_acc, "val_acc": val_acc})
        if val_acc > best_acc:            # 같은 값이면 먼저 나온 epoch를 남긴다
            best_acc, best_epoch = val_acc, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if epoch == 1 or epoch % 5 == 0 or epoch == args.epochs:
            print(f"    epoch {epoch:2d} | 학습 손실 {train_loss:.4f} 정확도 {train_acc * 100:5.1f}% | "
                  f"검증 손실 {val_loss:.4f} 정확도 {val_acc * 100:5.1f}%")

    model.load_state_dict(best_state)
    torch.save({"model": args.model, "state_dict": best_state, "classes": classes,
                "seq_length": X_train.shape[1], "num_features": X_train.shape[2],
                "dataset": args.data, "seed": seed, "best_epoch": best_epoch, "val_acc": best_acc,
                "dropout": args.dropout, "hand_drop": args.hand_drop},
               seed_dir / "best.pth")
    hist = pd.DataFrame(history)
    hist.round(5).to_csv(seed_dir / "history.csv", index=False)
    return model, hist, best_epoch, sum(p.numel() for p in model.parameters())


def append_experiment(row, overwrite):
    """results/experiments.csv에 한 줄 추가. 같은 실행 이름을 --overwrite로 다시 돌리면 예전 줄을 바꾼다"""
    EXPERIMENTS_CSV.parent.mkdir(parents=True, exist_ok=True)
    new = pd.DataFrame([row])
    if EXPERIMENTS_CSV.exists():
        old = pd.read_csv(EXPERIMENTS_CSV, encoding="utf-8-sig")
        if overwrite:
            old = old[old["run"] != row["run"]]
        new = pd.concat([old, new], ignore_index=True)
    # eval 열(val = 기본 분할의 검증 영상, cv = 교차 검증)은 run 바로 뒤에 둔다. 열이 생기기 전의 줄은 val
    new["eval"] = new["eval"].fillna("val") if "eval" in new else "val"
    cols = [c for c in new.columns if c != "eval"]
    cols.insert(cols.index("run") + 1, "eval")
    new[cols].to_csv(EXPERIMENTS_CSV, index=False, encoding="utf-8-sig")


def prepare_run_dir(run, overwrite):
    run_dir = RUNS_DIR / run
    if run_dir.exists():
        if not overwrite:
            raise SystemExit(f"[오류] {rel(run_dir)} 가 이미 있습니다. 다른 --run 이름을 쓰거나 --overwrite를 붙이세요.")
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True)
    return run_dir


def base_row(run, eval_name, args, cfg, params):
    """experiments.csv 한 줄의 공통 부분 (데이터셋과 학습 설정)"""
    return {"time": datetime.now().strftime("%Y-%m-%d %H:%M"), "run": run, "eval": eval_name,
            "data": args.data, "model": args.model,
            "features": cfg["features"], "src": cfg["src"] or "-", "split_by": cfg["split_by"],
            "seq_length": cfg["seq_length"], "stride": cfg["stride"],
            "cutoff_hz": "/".join(str(c) for c in cfg["postprocess_cutoff_hz"]),
            "max_gap": "/".join(str(g) for g in cfg["postprocess_max_gap"]),
            "seeds": " ".join(map(str, args.seeds)), "epochs": args.epochs, "lr": args.lr, "batch": args.batch,
            "params": params, "dropout": getattr(args, "dropout", 0.0), "hand_drop": getattr(args, "hand_drop", 0.0)}


# ---------------------------------------------------------------- 교차 검증 (--cv)

def norm_fit(coords):
    """p2와 같은 방법: 손이 없던 자리(NaN)를 빼고 좌표마다 평균·표준편차.
    한 번도 값이 없던 좌표는 평균 0, 표준편차가 0에 가까우면 1"""
    flat = coords.reshape(-1, coords.shape[-1])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mean, std = np.nanmean(flat, axis=0), np.nanstd(flat, axis=0)
    mean = np.where(np.isnan(mean), 0.0, mean).astype(np.float32)
    std = np.where(np.isnan(std) | (std < 1e-6), 1.0, std).astype(np.float32)
    return mean, std


def norm_apply(coords, masks, mean, std):
    """p2의 normalize와 같다: z-score를 한 뒤 손이 없던 자리를 0(= 학습 평균)으로, 검출 표시를 뒤에 붙인다"""
    x = np.nan_to_num((coords - mean) / std, nan=0.0)
    return np.concatenate([x, masks], axis=2).astype(np.float32)


def denormalize(X, mean, std, n_hands):
    """p2가 저장한 X에서 정규화 전 좌표(손이 없던 자리는 NaN)와 검출 표시를 되돌린다.
    X의 마지막 n_hands개 특징이 손마다의 검출 표시이고, 표시가 0인 손의 좌표는 원래 NaN이었다"""
    n_coords = X.shape[2] - n_hands
    per_hand = n_coords // n_hands
    coords = X[..., :n_coords] * std + mean
    masks = X[..., n_coords:].copy()
    for h in range(n_hands):
        coords[..., h * per_hand:(h + 1) * per_hand][masks[..., h] < 0.5] = np.nan
    return coords.astype(np.float32), masks


def train_fold(seed, X_tr, y_tr, X_te, y_te, num_classes, args, device):
    """교차 검증 한 겹: 정해 둔 epoch까지 학습하고 마지막 모델을 돌려준다.
    epoch마다 빼 둔 영상의 손실·정확도도 기록하지만, epoch를 고르는 데는 쓰지 않는다.
    X_te가 None이면 빼 둔 영상 없이 학습만 한다 (--final: 교차 검증과 똑같은 방법으로 전체 영상 학습)"""
    set_seed(seed)
    loader = DataLoader(TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr)),
                        batch_size=args.batch, shuffle=True, generator=torch.Generator().manual_seed(seed))
    te_loader = (None if X_te is None else
                 DataLoader(TensorDataset(torch.from_numpy(X_te), torch.from_numpy(y_te)), batch_size=256))
    model = build_model(args.model, X_tr.shape[1], X_tr.shape[2], num_classes, args.dropout).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    augment = make_hand_drop(args.hand_drop, seed)
    history = []
    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = run_epoch(model, loader, criterion, device, optimizer, augment)
        rec = {"epoch": epoch, "train_loss": train_loss, "train_acc": train_acc}
        if te_loader is not None:
            val_loss, val_acc = run_epoch(model, te_loader, criterion, device)
            rec.update(val_loss=val_loss, val_acc=val_acc, val_windows=len(y_te))
        history.append(rec)
    return model, pd.DataFrame(history)


def pooled_curves(hist_all, seeds):
    """겹마다의 기록을 epoch별로 합친다: 학습은 겹 평균, 빼 둔 영상은 구간 수로 가중 평균 (= 모든 겹을 합친 정확도)"""
    histories = {}
    for seed in seeds:
        h = hist_all[hist_all["seed"] == seed]
        w = h["val_windows"]
        g = h.assign(vl=h["val_loss"] * w, va=h["val_acc"] * w).groupby("epoch")
        histories[seed] = pd.DataFrame({
            "epoch": g.size().index,
            "train_loss": g["train_loss"].mean().values, "train_acc": g["train_acc"].mean().values,
            "val_loss": (g["vl"].sum() / g["val_windows"].sum()).values,
            "val_acc": (g["va"].sum() / g["val_windows"].sum()).values})
    return histories


def shortcut_counts(model, X, meta, classes, device):
    """손 지우기 시험 (p4의 shortcut_check와 같은 기준): 썰기가 아닌 구간 중 지울 손이 잡혀 있던 구간에서
    그 손을 지우기 전·후에 썰기로 예측한 수. 교차 검증에서는 빼 둔 영상에 쓴다"""
    target = classes.index(SHORTCUT_CLASS)
    rows = []
    for slot, hand in enumerate(HAND_SLOTS):
        sel = ((meta["label"] != SHORTCUT_CLASS) & (meta[f"{hand}_valid_%"] >= HAND_PRESENT_PCT)).to_numpy()
        if not sel.any():
            continue
        before = predict(model, X[sel], len(classes), device).argmax(axis=1)
        after = predict(model, remove_hand(X[sel], slot), len(classes), device).argmax(axis=1)
        rows.append({"removed_hand": hand, "windows": int(sel.sum()),
                     "slice_before": int((before == target).sum()), "slice_after": int((after == target).sum()),
                     "changed": int((before != after).sum())})
    return rows


def load_trainval(dataset_dir):
    """p2의 학습·검증 구간을 합치고, 정규화 전 좌표(손이 없던 자리는 NaN)와 검출 표시로 되돌린다. test는 읽지 않는다"""
    parts = {s: A.load_split(dataset_dir, s) for s in ("train", "val")}
    X_all = np.concatenate([parts[s][0] for s in parts])
    y_all = np.concatenate([parts[s][1] for s in parts])
    meta = pd.concat([parts[s][2].assign(p2_split=s) for s in parts], ignore_index=True)
    stats = np.load(dataset_dir / "norm_stats.npz")
    coords, masks = denormalize(X_all, stats["mean"], stats["std"], len(HAND_SLOTS))
    return X_all, y_all, meta, coords, masks


def run_cv(args, dataset_dir, cfg, classes, device):
    if cfg["split_by"] != "video":
        raise SystemExit("[오류] --cv는 영상 단위로 나눈 데이터셋에만 씁니다 (p2 --split-by video).")
    X_all, y_all, meta, coords, masks = load_trainval(dataset_dir)          # test는 읽지 않는다
    videos = list(dict.fromkeys(meta.sort_values(["y", "video"])["video"]))     # 클래스 순서, 그 안에서 이름 순서

    run = args.run or f"{args.model}_{args.data}_cv"
    run_dir = prepare_run_dir(run, args.overwrite)
    params = sum(p.numel() for p in build_model(args.model, X_all.shape[1], X_all.shape[2], len(classes)).parameters())
    print(f"교차 검증 '{run}': 데이터셋 {args.data}, 모델 {args.model}, 장치 {device}")
    print(f"  영상 {len(videos)}개, 구간 {len(X_all)}개. 영상 하나씩 빼서 평가 "
          f"(겹 {len(videos)}개 x 시드 {len(args.seeds)}개 = 학습 {len(videos) * len(args.seeds)}번)")
    print(f"  {args.epochs} epoch 고정 (마지막 모델로 평가), 학습률 {args.lr}, 배치 {args.batch}"
          + (f", dropout {args.dropout}" if args.dropout else "")
          + (f", 손 지우기 증강 {args.hand_drop}" if args.hand_drop else "") + "\n")

    preds, hists, sc_rows = [], [], []
    start = time.time()
    for k, video in enumerate(videos, 1):
        te = (meta["video"] == video).to_numpy()
        mean, std = norm_fit(coords[~te])                  # 이 겹의 학습 구간으로만
        X_tr, X_te = norm_apply(coords[~te], masks[~te], mean, std), norm_apply(coords[te], masks[te], mean, std)
        fold_preds = []
        for seed in args.seeds:
            model, hist = train_fold(seed, X_tr, y_all[~te], X_te, y_all[te], len(classes), args, device)
            pdf = A.add_predictions(meta[te], predict(model, X_te, len(classes), device), classes)
            pdf.insert(0, "seed", seed)
            pdf.insert(1, "fold", k)
            fold_preds.append(pdf)
            hists.append(hist.assign(seed=seed, fold=k, video=video))
            # 손 지우기 시험 (예측만 한다. 다음 시드는 set_seed로 난수를 다시 맞추므로 학습 결과에 영향 없음)
            sc_rows += [dict(r, seed=seed, fold=k, video=video)
                        for r in shortcut_counts(model, X_te, meta[te], classes, device)]
        preds += fold_preds
        v = A.video_level(pd.concat(fold_preds), classes).iloc[0]
        accs = "/".join(f"{p['correct'].mean() * 100:.0f}" for p in fold_preds)
        print(f"  [{k:2d}/{len(videos)}] {video:16s} {te.sum():3d}구간 | 시드별 정확도 {accs}% | "
              f"영상 판정 {v['pred']} ({v['confidence']:.2f})" + ("" if v["correct"] else "  <- 틀림")
              + f"  [{time.time() - start:.0f}초]")

    all_preds = pd.concat(preds, ignore_index=True)
    all_preds.to_csv(run_dir / "cv_predictions.csv", index=False, encoding="utf-8-sig")
    hist_all = pd.concat(hists, ignore_index=True)[["seed", "fold", "video", "epoch", "train_loss", "val_loss",
                                                    "train_acc", "val_acc", "val_windows"]]
    hist_all.round(5).to_csv(run_dir / "cv_history.csv", index=False, encoding="utf-8-sig")

    # ---- 시드마다 겹을 모두 합친 지표
    records = []
    last = hist_all[hist_all["epoch"] == args.epochs]
    for seed in args.seeds:
        p = all_preds[all_preds["seed"] == seed]
        per_class = A.per_class_accuracy(A.confusion(p["y"], p["pred_idx"], len(classes)))
        vdf = A.video_level(p, classes)
        rec = {"seed": seed, "cv_acc": p["correct"].mean() * 100,
               "cv_balanced_acc": np.nanmean(per_class) * 100,
               "cv_video_acc": vdf["correct"].mean() * 100,
               "cv_videos_correct": int(vdf["correct"].sum()),
               "train_acc_last": last[last["seed"] == seed]["train_acc"].mean() * 100}
        rec.update({f"acc_{c}": v * 100 for c, v in zip(classes, per_class)})
        records.append(rec)
    seeds_df = pd.DataFrame(records)
    seeds_df.round(2).to_csv(run_dir / "seeds.csv", index=False)
    stats = {k: A.mean_std(seeds_df[k]) for k in seeds_df.columns if k != "seed"}

    # ---- 손 지우기 시험: 겹을 모두 합쳐 시드·손마다 비율 (p4의 shortcut.csv와 같은 열)
    sc = pd.DataFrame(sc_rows)
    sc.to_csv(run_dir / "cv_shortcut_folds.csv", index=False, encoding="utf-8-sig")
    sc_sum = sc.groupby(["removed_hand", "seed"], sort=False)[["windows", "slice_before", "slice_after", "changed"]].sum()
    sc_seed = pd.DataFrame({"windows": sc_sum["windows"],
                            "slice_before_%": (sc_sum["slice_before"] / sc_sum["windows"] * 100).round(1),
                            "slice_after_%": (sc_sum["slice_after"] / sc_sum["windows"] * 100).round(1),
                            "changed_%": (sc_sum["changed"] / sc_sum["windows"] * 100).round(1)}).reset_index()
    sc_seed.to_csv(run_dir / "cv_shortcut.csv", index=False, encoding="utf-8-sig")
    sc_stats = {(hand, col): A.mean_std(g[col]) for hand, g in sc_seed.groupby("removed_hand", sort=False)
                for col in ("slice_before_%", "slice_after_%", "changed_%")}

    # ---- 영상마다: 시드들의 확률을 평균해 판정, 시드마다 맞혔는지, 손 검출률
    vids = A.video_level(all_preds, classes)
    vids["windows"] //= len(args.seeds)              # 시드마다 같은 구간이 반복되므로 영상의 구간 수로 되돌린다
    seed_hits =pd.concat([A.video_level(all_preds[all_preds["seed"] == s], classes) for s in args.seeds])
    vids["seeds_correct"] = vids["video"].map(seed_hits.groupby("video")["correct"].sum()).astype(int)
    one_seed = all_preds[all_preds["seed"] == args.seeds[0]]
    for col in ("right_valid_%", "left_valid_%", "both_hands_%"):
        if col in one_seed:
            vids[col] = vids["video"].map(one_seed.groupby("video")[col].mean().round(1))
    vids.to_csv(run_dir / "cv_videos.csv", index=False, encoding="utf-8-sig")

    cm = A.confusion(all_preds["y"], all_preds["pred_idx"], len(classes))
    A.plot_confusion(cm, classes, run_dir / "cv_confusion_window.png",
                     f"{run} | leave-one-video-out, windows | {len(args.seeds)} seeds pooled")
    A.plot_confusion(A.confusion(vids["y"], vids["pred_idx"], len(classes)), classes,
                     run_dir / "cv_confusion_video.png",
                     f"{run} | leave-one-video-out, videos | mean of {len(args.seeds)} seeds")
    A.plot_curves(pooled_curves(hist_all, args.seeds), run_dir / "cv_curves.png",
                  f"{run}: val = held-out videos pooled", mark_best=False)
    groups = A.group_accuracy(all_preds)
    groups.to_csv(run_dir / "cv_groups.csv", index=False, encoding="utf-8-sig")
    pairs = A.confused_pairs(cm, classes)

    summary = {"run": run, "eval": "cv (leave-one-video-out)", "dataset": cfg, "model": args.model, "params": params,
               "seeds": args.seeds, "epochs": args.epochs, "lr": args.lr, "batch": args.batch, "device": str(device),
               "dropout": args.dropout, "hand_drop": args.hand_drop,
               "note": args.note, "videos": videos, "per_seed": records,
               "mean_std": {k: [round(m, 2), round(s, 2)] for k, (m, s) in stats.items()},
               "shortcut_mean_std": {f"{h}_removed_{c}": [round(m, 2), round(s, 2)] for (h, c), (m, s) in sc_stats.items()},
               "confused_pairs": pairs}
    with open(run_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False, default=float)

    row = base_row(run, "cv", args, cfg, params)
    row.update({"val_windows": len(X_all), "val_videos": len(videos)})
    for key in ("cv_acc", "cv_balanced_acc", "cv_video_acc"):
        row[f"{key}_%"], row[f"{key}_std"] = round(stats[key][0], 2), round(stats[key][1], 2)
    for c in classes:
        row[f"acc_{c}_%"] = round(stats[f"acc_{c}"][0], 1)
    row["top_confusion"] = "; ".join(f"{p['true']}->{p['pred']} {p['rate_%']}%" for p in pairs)
    row["note"] = args.note
    row["train_acc_last_%"] = round(stats["train_acc_last"][0], 2)
    for (hand, col), (m, _) in sc_stats.items():
        if col != "changed_%":
            row[f"cv_shortcut_{hand}_removed_{col}"] = round(m, 1)
    append_experiment(row, args.overwrite)

    # ---- 화면 요약
    print(f"\n===== '{run}' 교차 검증 결과 (영상 {len(videos)}개를 하나씩 빼서 평가, "
          f"시드 {len(args.seeds)}개 평균 ± 표준편차) =====")
    print(f"  구간 단위 정확도       {A.fmt(*stats['cv_acc'])}%   (구간 {len(X_all)}개)")
    print(f"  클래스 평균 정확도     {A.fmt(*stats['cv_balanced_acc'])}%   (클래스마다 정확도를 구해 평균)")
    print(f"  영상 단위 정확도       {A.fmt(*stats['cv_video_acc'])}%   "
          f"({len(videos)}개 중 {stats['cv_videos_correct'][0]:.1f}개)")
    print(f"  학습 정확도 (마지막 epoch, 겹 평균) {A.fmt(*stats['train_acc_last'])}%")
    print("  클래스별: " + ", ".join(f"{c} {stats[f'acc_{c}'][0]:.1f}%" for c in classes))
    for hand in HAND_SLOTS:
        if (hand, "slice_after_%") in sc_stats:
            print(f"  손 지우기 시험 ({hand} 손을 지움, 썰기가 아닌 빼 둔 구간): 썰기 예측 "
                  f"{sc_stats[(hand, 'slice_before_%')][0]:.1f} -> {A.fmt(*sc_stats[(hand, 'slice_after_%')])}%")
    if pairs:
        print("  많이 헷갈린 쌍 (정답 -> 예측, 그 클래스 구간 중 비율): "
              + ", ".join(f"{p['true']}->{p['pred']} {p['rate_%']}%" for p in pairs))
    wrong = vids[~vids["correct"]]
    print(f"  틀린 영상 (시드 확률 평균): " + (", ".join(
        f"{r['video']} -> {r['pred']} ({r['confidence']:.2f})" for _, r in wrong.iterrows()) or "없음"))
    low = groups[groups["group"] != "true"].sort_values("accuracy_%").head(3)
    if len(low):
        print("  정확도가 낮은 조건: " + ", ".join(
            f"{r['group']}={r['value']} {r['accuracy_%']}% ({r['windows']}구간)" for _, r in low.iterrows()))
    print(f"  모델 파라미터 {params:,}개, 걸린 시간 {(time.time() - start) / 60:.1f}분")
    print(f"\n결과 -> {rel(run_dir)}/   실험 기록 -> {rel(EXPERIMENTS_CSV)}")


# ---------------------------------------------------------------- 최종 모델 (--final)

def run_final(args, dataset_dir, cfg, classes, device):
    """교차 검증으로 고른 설정을 학습·검증 영상 전체로 다시 학습해 저장한다 (p4가 테스트에 쓴다).
    교차 검증의 한 겹과 같은 방법이다: 같은 train_fold, 정해 둔 epoch, 마지막 모델. 다른 점은 빼 둔 영상이 없는 것뿐이다.
    정규화 통계도 전체 학습 구간으로 다시 구해 모델과 함께 저장한다"""
    if cfg["split_by"] != "video":
        raise SystemExit("[오류] --final은 영상 단위로 나눈 데이터셋에만 씁니다 (p2 --split-by video).")
    X_all, y_all, meta, coords, masks = load_trainval(dataset_dir)          # test는 읽지 않는다
    mean, std = norm_fit(coords)
    X = norm_apply(coords, masks, mean, std)
    videos = list(dict.fromkeys(meta.sort_values(["y", "video"])["video"]))

    run = args.run or f"{args.model}_{args.data}_final"
    run_dir = prepare_run_dir(run, args.overwrite)
    np.savez(run_dir / "norm_stats.npz", mean=mean, std=std)
    print(f"최종 모델 '{run}': 데이터셋 {args.data}, 모델 {args.model}, 장치 {device}")
    print(f"  학습: 영상 {len(videos)}개 전체, 구간 {len(X)}개 (테스트 영상은 읽지 않음)")
    print(f"  {args.epochs} epoch 고정 (교차 검증과 같은 방법), 학습률 {args.lr}, 배치 {args.batch}, 시드 {args.seeds}\n")

    records, start = [], time.time()
    for seed in args.seeds:
        seed_dir = run_dir / f"seed{seed}"
        seed_dir.mkdir()
        t0 = time.time()
        model, hist = train_fold(seed, X, y_all, None, None, len(classes), args, device)
        hist.round(5).to_csv(seed_dir / "history.csv", index=False)
        params = sum(p.numel() for p in model.parameters())
        torch.save({"model": args.model, "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                    "classes": classes, "seq_length": X.shape[1], "num_features": X.shape[2],
                    "dataset": args.data, "dataset_created": cfg.get("created"), "features": cfg["features"],
                    "seed": seed, "epochs": args.epochs, "norm_mean": mean, "norm_std": std,
                    "train_videos": videos, "train_windows": len(X),
                    "dropout": args.dropout, "hand_drop": args.hand_drop},
                   seed_dir / "final.pth")
        rec = {"seed": seed, "train_acc_last": hist["train_acc"].iloc[-1] * 100,
               "train_loss_last": hist["train_loss"].iloc[-1]}
        records.append(rec)
        print(f"  [시드 {seed}] 마지막 epoch 학습 정확도 {rec['train_acc_last']:.1f}%, 손실 {rec['train_loss_last']:.4f}"
              f"  [{time.time() - t0:.0f}초] -> {rel(seed_dir / 'final.pth')}")

    seeds_df = pd.DataFrame(records)
    seeds_df.round(4).to_csv(run_dir / "seeds.csv", index=False)
    summary = {"run": run, "eval": "final (학습·검증 영상 전체로 학습, 평가 없음)", "dataset": cfg, "model": args.model,
               "params": params, "seeds": args.seeds, "epochs": args.epochs, "lr": args.lr, "batch": args.batch,
               "dropout": args.dropout, "hand_drop": args.hand_drop,
               "device": str(device), "note": args.note, "videos": videos, "train_windows": len(X),
               "per_seed": records}
    with open(run_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False, default=float)
    row = base_row(run, "final", args, cfg, params)
    row.update({"train_windows": len(X), "train_videos": len(videos),
                "train_acc_last_%": round(seeds_df["train_acc_last"].mean(), 2), "note": args.note})
    append_experiment(row, args.overwrite)
    print(f"\n  모델 파라미터 {params:,}개, 걸린 시간 {(time.time() - start) / 60:.1f}분")
    print(f"결과 -> {rel(run_dir)}/   다음 단계: python scripts/p4_evaluate_test.py --run {run}")


def main():
    parser = argparse.ArgumentParser(description="모델 학습(기본: 베이스라인 MLP)과 검증 진단")
    parser.add_argument("--data", default="base", help="data/dataset/ 아래 데이터셋 이름 (기본 base)")
    parser.add_argument("--run", help="실행 이름 (기본: <모델>_<데이터셋>)")
    parser.add_argument("--model", choices=list(MODELS), default="mlp",
                        help="mlp (베이스라인, 기본), cnn (시간축 1D-CNN), gru (순서대로 읽는 GRU)")
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS, help=f"시드 목록 (기본 {SEEDS})")
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--lr", type=float, default=LEARNING_RATE)
    parser.add_argument("--batch", type=int, default=BATCH_SIZE)
    parser.add_argument("--device", default="cpu", help="cpu (기본) 또는 cuda")
    parser.add_argument("--note", default="", help="실험 표에 남길 메모 (진단, 바꾼 것)")
    parser.add_argument("--overwrite", action="store_true", help="같은 실행 이름의 결과를 지우고 다시 만든다")
    parser.add_argument("--dropout", type=float, default=0.0,
                        help="실험 5: 분류층 바로 앞 dropout 비율 (기본 0 = 쓰지 않음)")
    parser.add_argument("--hand-drop", type=float, default=0.0,
                        help="실험 6: 두 손이 다 잡힌 학습 구간마다 한 손을 지울 확률 (기본 0 = 지우지 않음)")
    parser.add_argument("--cv", action="store_true",
                        help="교차 검증: 영상을 하나씩 빼서 평가한다 (실행 이름 기본: <모델>_<데이터셋>_cv)")
    parser.add_argument("--final", action="store_true",
                        help="최종 모델: 학습·검증 영상 전체로 교차 검증과 같은 방법으로 학습해 저장한다 "
                             "(실행 이름 기본: <모델>_<데이터셋>_final, 테스트는 p4)")
    args = parser.parse_args()
    if args.cv and args.final:
        parser.error("--cv와 --final은 함께 쓸 수 없습니다")

    dataset_dir = DATASET_DIR / args.data
    if not (dataset_dir / "config.json").exists():
        raise SystemExit(f"[오류] 데이터셋이 없습니다: {rel(dataset_dir)}. p2를 먼저 실행하세요.")
    cfg = A.load_config(dataset_dir)
    classes = cfg["classes"]
    device = torch.device(args.device)
    if args.cv:
        run_cv(args, dataset_dir, cfg, classes, device)
        return
    if args.final:
        run_final(args, dataset_dir, cfg, classes, device)
        return
    data = {s: A.load_split(dataset_dir, s) for s in ("train", "val", "holdout")}   # test는 읽지 않는다
    has_holdout = data["holdout"] is not None and len(data["holdout"][1]) > 0

    run = args.run or f"{args.model}_{args.data}"
    run_dir = prepare_run_dir(run, args.overwrite)

    X_train, X_val = data["train"][0], data["val"][0]
    print(f"실행 '{run}': 데이터셋 {args.data}, 모델 {args.model}, 장치 {device}")
    print(f"  학습 {X_train.shape}, 검증 {X_val.shape}" + (f", holdout {data['holdout'][0].shape}" if has_holdout else ""))
    print(f"  시드 {args.seeds}, {args.epochs} epoch, 학습률 {args.lr}, 배치 {args.batch}")

    histories, preds, records = {}, [], []
    for seed in args.seeds:
        print(f"\n  [시드 {seed}]")
        seed_dir = run_dir / f"seed{seed}"
        seed_dir.mkdir()
        start = time.time()
        model, hist, best_epoch, params = train_one_seed(seed, data, classes, args, device, seed_dir)

        pdf = A.add_predictions(data["val"][2], predict(model, X_val, len(classes), device), classes)
        pdf.insert(0, "seed", seed)
        pdf.to_csv(seed_dir / "val_predictions.csv", index=False, encoding="utf-8-sig")
        vdf = A.video_level(pdf, classes)
        cm = A.confusion(pdf["y"], pdf["pred_idx"], len(classes))
        rec = {"seed": seed, "best_epoch": best_epoch,
               "val_acc": pdf["correct"].mean() * 100,
               "last_epoch_val_acc": hist["val_acc"].iloc[-1] * 100,
               "val_video_acc": vdf["correct"].mean() * 100,
               "train_acc_at_best": hist["train_acc"].iloc[best_epoch - 1] * 100}
        rec.update({f"acc_{c}": v * 100 for c, v in zip(classes, A.per_class_accuracy(cm))})
        if has_holdout:
            hdf = A.add_predictions(data["holdout"][2], predict(model, data["holdout"][0], len(classes), device), classes)
            hdf.to_csv(seed_dir / "holdout_predictions.csv", index=False, encoding="utf-8-sig")
            rec["holdout_acc"] = hdf["correct"].mean() * 100
            rec["holdout_video_acc"] = A.video_level(hdf, classes)["correct"].mean() * 100
        records.append(rec)
        histories[seed] = hist
        preds.append(pdf)
        print(f"    -> 저장한 epoch {best_epoch}: 검증 정확도 {rec['val_acc']:.1f}% "
              f"(마지막 epoch {rec['last_epoch_val_acc']:.1f}%), 영상 단위 {rec['val_video_acc']:.1f}%"
              + (f", holdout {rec['holdout_acc']:.1f}%" if has_holdout else "")
              + f"  [{time.time() - start:.0f}초]")

    # ---- 그림과 표 (그림은 첫 번째 시드의 모델, 조건별 정확도는 시드 평균)
    first = preds[0]
    A.plot_curves(histories, run_dir / "curves.png", run)
    A.plot_confusion(A.confusion(first["y"], first["pred_idx"], len(classes)), classes,
                     run_dir / "val_confusion_window.png", f"{run} | validation, windows | seed {args.seeds[0]}")
    first_videos = A.video_level(first, classes)
    first_videos.to_csv(run_dir / "val_videos.csv", index=False, encoding="utf-8-sig")
    A.plot_confusion(A.confusion(first_videos["y"], first_videos["pred_idx"], len(classes)), classes,
                     run_dir / "val_confusion_video.png", f"{run} | validation, videos | seed {args.seeds[0]}")
    all_preds = pd.concat(preds, ignore_index=True)
    groups = A.group_accuracy(all_preds)
    groups.to_csv(run_dir / "val_groups.csv", index=False, encoding="utf-8-sig")
    pairs = A.confused_pairs(A.confusion(all_preds["y"], all_preds["pred_idx"], len(classes)), classes)

    seeds_df = pd.DataFrame(records)
    seeds_df.round(2).to_csv(run_dir / "seeds.csv", index=False)
    stats = {k: A.mean_std(seeds_df[k]) for k in seeds_df.columns if k != "seed"}

    summary = {"run": run, "dataset": cfg, "model": args.model, "params": params, "seeds": args.seeds,
               "epochs": args.epochs, "lr": args.lr, "batch": args.batch, "device": str(device), "note": args.note,
               "per_seed": records, "mean_std": {k: [round(m, 2), round(s, 2)] for k, (m, s) in stats.items()},
               "confused_pairs": pairs}
    with open(run_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False, default=float)

    row = base_row(run, "val", args, cfg, params)
    row.update({"train_windows": len(X_train), "val_windows": len(X_val),
                "val_videos": data["val"][2]["video"].nunique()})
    for key, label in [("val_acc", "val_acc"), ("val_video_acc", "val_video_acc"),
                       ("last_epoch_val_acc", "last_epoch_val_acc"), ("holdout_acc", "holdout_acc")]:
        if key in stats:
            row[f"{label}_%"], row[f"{label}_std"] = round(stats[key][0], 2), round(stats[key][1], 2)
    row["best_epoch_mean"] = round(stats["best_epoch"][0], 1)
    for c in classes:
        row[f"acc_{c}_%"] = round(stats[f"acc_{c}"][0], 1)
    row["top_confusion"] = "; ".join(f"{p['true']}->{p['pred']} {p['rate_%']}%" for p in pairs)
    row["note"] = args.note
    append_experiment(row, args.overwrite)

    # ---- 화면 요약
    print(f"\n===== '{run}' 검증 결과 (시드 {len(args.seeds)}개 평균 ± 표준편차) =====")
    print(f"  구간 단위 정확도      {A.fmt(*stats['val_acc'])}%")
    print(f"  영상 단위 정확도      {A.fmt(*stats['val_video_acc'])}%")
    print(f"  마지막 epoch였다면    {A.fmt(*stats['last_epoch_val_acc'])}%   "
          f"(저장한 epoch 평균 {stats['best_epoch'][0]:.1f})")
    print(f"  저장한 epoch의 학습 정확도 {A.fmt(*stats['train_acc_at_best'])}%   (검증과 차이가 크면 과적합)")
    print("  클래스별: " + ", ".join(f"{c} {stats[f'acc_{c}'][0]:.1f}%" for c in classes))
    if pairs:
        print("  많이 헷갈린 쌍 (정답 -> 예측, 그 클래스 구간 중 비율): "
              + ", ".join(f"{p['true']}->{p['pred']} {p['rate_%']}%" for p in pairs))
    if has_holdout:
        gap = stats["val_acc"][0] - stats["holdout_acc"][0]
        print(f"  holdout(학습에 안 쓴 영상) 정확도 {A.fmt(*stats['holdout_acc'])}%"
              f"  -> 구간 단위 검증이 {gap:+.1f}%p 부풀려짐")
    low = groups[groups["group"] != "true"].sort_values("accuracy_%").head(3)
    if len(low):
        print("  정확도가 낮은 조건: " + ", ".join(
            f"{r['group']}={r['value']} {r['accuracy_%']}% ({r['windows']}구간)" for _, r in low.iterrows()))
    print(f"  모델 파라미터 {params:,}개")
    print(f"\n결과 -> {rel(run_dir)}/   실험 기록 -> {rel(EXPERIMENTS_CSV)}")


if __name__ == "__main__":
    main()
