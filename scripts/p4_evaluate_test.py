"""
p4_evaluate_test.py
p3 --final로 저장한 최종 모델을 테스트 영상으로 한 번만 평가한다.
(실행 순서: p1 -> p1_2 -> p2 -> p3 --cv (설정 비교) -> p3 --final (최종 모델) -> p4)

왜 따로 두나
  테스트 결과를 보고 모델이나 설정을 고치면, 테스트는 더 이상 "처음 보는 영상"이 아니게 된다.
  그래서 p3(학습·비교)는 테스트를 읽지 않는다. 최종 모델을 먼저 정한 뒤, 이 스크립트로 한 번만 본다.

입력:  results/runs/<실행>/seed*/final.pth      (p3 --final. 모델과 정규화 통계)
       data/dataset/<데이터셋>/X_test.npy 등    (p2. 테스트 영상의 구간)
정규화: p2가 저장한 X_test는 p2의 학습 영상 통계로 정규화돼 있다. 정규화 전 값으로 되돌린 뒤
        최종 모델의 통계(학습·검증 영상 전체)로 다시 정규화한다. 교차 검증의 겹마다 한 것과 같은 방법이다.
지표 (교차 검증과 같은 방식)
  시드마다 구간 정확도, 클래스 평균 정확도, 영상 정확도를 구해 평균 ± 표준편차
  영상 판정: 시드들의 구간 확률을 영상마다 평균해 가장 높은 클래스 (test_videos.csv)
지름길 확인 (shortcut.csv)
  썰기가 아닌 테스트 구간 중 한 손이 있는 구간에서 그 손(좌표와 검출 표시)을 지우면 썰기로 바뀌는 비율.
  오른손을 지웠을 때 이 비율이 높으면 모델이 "오른손이 없으면 썰기"로 판단하는 것이고,
  칼 든 손이 거의 안 잡힌 테스트 썰기의 정답은 동작을 알아본 증거가 되지 못한다. 왼손을 지운 결과는 비교용이다.

출력:  results/runs/<실행>/test/
         test_predictions.csv        구간마다 정답, 예측, 확률 (시드별)
         test_videos.csv             영상마다 판정 (시드 확률 평균), 맞힌 시드 수, 손 검출률
         test_confusion_window.png   혼동 행렬, 구간 단위 (시드를 모두 합침)
         test_confusion_video.png    혼동 행렬, 영상 단위
         seeds.csv, shortcut.csv, summary.json
       results/experiments.csv 에 한 줄 추가 (run = <실행>_test, eval = test)

실행:  python scripts/p4_evaluate_test.py --run gru_base_wrist_final --note "최종 모델 테스트"
       테스트는 한 번만 본다. 이미 본 실행은 --overwrite 없이는 다시 돌지 않는다 (다시 본다면 그 이유를 적어 둔다).
"""
import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
import analysis as A
import p3_train_mlp as P3
from config import DATASET_DIR, HAND_SLOTS, RUNS_DIR

SHORTCUT_CLASS = "slice"     # 지름길로 의심하는 예측 ("손이 없으면 썰기")
HAND_PRESENT_PCT = 50.0      # 지름길 확인에 쓰는 구간: 지울 손이 구간 프레임의 이 % 이상에서 잡힌 구간


def load_final_models(run_dir):
    """p3 --final이 저장한 시드별 모델과 정규화 통계"""
    paths = sorted(Path(run_dir).glob("seed*/final.pth"))
    if not paths:
        raise SystemExit(f"[오류] {P3.rel(run_dir)}/seed*/final.pth 가 없습니다. p3 --final을 먼저 실행하세요.")
    models = []
    for path in paths:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        model = P3.build_model(ckpt["model"], ckpt["seq_length"], ckpt["num_features"], len(ckpt["classes"]))
        model.load_state_dict(ckpt["state_dict"])
        models.append((ckpt["seed"], model.eval(), ckpt))
    first = models[0][2]
    for _, _, ckpt in models[1:]:
        if not (np.array_equal(ckpt["norm_mean"], first["norm_mean"]) and ckpt["dataset"] == first["dataset"]):
            raise SystemExit("[오류] 시드마다 데이터셋이나 정규화 통계가 다릅니다. p3 --final을 다시 실행하세요.")
    return models


def prepare_split(dataset_dir, mean, std, split="test"):
    """p2의 구간을 정규화 전 값으로 되돌린 뒤 최종 모델의 통계로 다시 정규화한다"""
    part = A.load_split(dataset_dir, split)
    if part is None or len(part[1]) == 0:
        raise SystemExit(f"[오류] {P3.rel(dataset_dir)}에 {split} 세트가 없습니다. 테스트 영상을 넣고 p1 -> p1_2 -> p2를 실행하세요.")
    X, y, meta = part
    stats = np.load(Path(dataset_dir) / "norm_stats.npz")
    coords, masks = P3.denormalize(X, stats["mean"], stats["std"], len(HAND_SLOTS))
    return P3.norm_apply(coords, masks, mean, std), y, meta


def remove_hand(X, slot, n_hands=len(HAND_SLOTS)):
    """정규화된 X에서 한 손을 지운다: 좌표는 0(손이 없을 때 넣는 값과 같음), 검출 표시는 0"""
    X = X.copy()
    n_coords = X.shape[2] - n_hands
    per_hand = n_coords // n_hands
    X[..., slot * per_hand:(slot + 1) * per_hand] = 0.0
    X[..., n_coords + slot] = 0.0
    return X


def split_metrics(pdf, classes):
    per_class = A.per_class_accuracy(A.confusion(pdf["y"], pdf["pred_idx"], len(classes)))
    vdf = A.video_level(pdf, classes)
    rec = {"test_acc": pdf["correct"].mean() * 100,
           "test_balanced_acc": np.nanmean(per_class) * 100,
           "test_video_acc": vdf["correct"].mean() * 100,
           "test_videos_correct": int(vdf["correct"].sum())}
    rec.update({f"acc_{c}": v * 100 for c, v in zip(classes, per_class)})
    return rec


def shortcut_check(models, X, meta, classes):
    """썰기가 아닌 구간에서 한 손을 지우면 썰기로 바뀌는 비율 (시드마다)"""
    target = classes.index(SHORTCUT_CLASS)
    rows = []
    for slot, hand in enumerate(HAND_SLOTS):
        sel = ((meta["label"] != SHORTCUT_CLASS) & (meta[f"{hand}_valid_%"] >= HAND_PRESENT_PCT)).to_numpy()
        for seed, model, _ in models:
            if sel.sum() == 0:
                continue
            before = P3.predict(model, X[sel], len(classes), "cpu").argmax(axis=1)
            after = P3.predict(model, remove_hand(X[sel], slot), len(classes), "cpu").argmax(axis=1)
            rows.append({"removed_hand": hand, "seed": seed, "windows": int(sel.sum()),
                         "slice_before_%": round((before == target).mean() * 100, 1),
                         "slice_after_%": round((after == target).mean() * 100, 1),
                         "changed_%": round((before != after).mean() * 100, 1)})
    return pd.DataFrame(rows)


def evaluate(run_dir, dataset_dir, out_dir):
    """최종 모델을 dataset_dir의 test 세트로 평가해 out_dir에 저장한다. 요약 dict를 돌려준다"""
    models = load_final_models(run_dir)
    ckpt = models[0][2]
    classes = ckpt["classes"]
    X, y, meta = prepare_split(dataset_dir, ckpt["norm_mean"], ckpt["norm_std"])
    leaked = sorted(set(meta["video"]) & set(ckpt["train_videos"]))
    if leaked:
        raise SystemExit(f"[오류] 테스트 영상이 최종 모델의 학습에 들어 있습니다: {', '.join(leaked)}")

    preds, records = [], []
    for seed, model, _ in models:
        pdf = A.add_predictions(meta, P3.predict(model, X, len(classes), "cpu"), classes)
        pdf.insert(0, "seed", seed)
        preds.append(pdf)
        records.append({"seed": seed, **split_metrics(pdf, classes)})
    all_preds = pd.concat(preds, ignore_index=True)
    seeds_df = pd.DataFrame(records)
    stats = {k: A.mean_std(seeds_df[k]) for k in seeds_df.columns if k != "seed"}

    vids = A.video_level(all_preds, classes)
    vids["windows"] //= len(models)
    seed_hits = pd.concat([A.video_level(p, classes) for p in preds])
    vids["seeds_correct"] = vids["video"].map(seed_hits.groupby("video")["correct"].sum()).astype(int)
    for col in ("right_valid_%", "left_valid_%", "both_hands_%"):
        if col in meta:
            vids[col] = vids["video"].map(meta.groupby("video")[col].mean().round(1))
    cm = A.confusion(all_preds["y"], all_preds["pred_idx"], len(classes))
    pairs = A.confused_pairs(cm, classes)
    shortcut = shortcut_check(models, X, meta, classes)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    all_preds.to_csv(out_dir / "test_predictions.csv", index=False, encoding="utf-8-sig")
    vids.to_csv(out_dir / "test_videos.csv", index=False, encoding="utf-8-sig")
    seeds_df.round(2).to_csv(out_dir / "seeds.csv", index=False)
    shortcut.to_csv(out_dir / "shortcut.csv", index=False, encoding="utf-8-sig")
    run = Path(run_dir).name
    A.plot_confusion(cm, classes, out_dir / "test_confusion_window.png",
                     f"{run} | test, windows | {len(models)} seeds pooled")
    A.plot_confusion(A.confusion(vids["y"], vids["pred_idx"], len(classes)), classes,
                     out_dir / "test_confusion_video.png", f"{run} | test, videos | mean of {len(models)} seeds")
    summary = {"run": run, "eval": "test", "dataset": ckpt["dataset"], "dataset_created": ckpt.get("dataset_created"),
               "model": ckpt["model"], "features": ckpt.get("features"), "seeds": [s for s, _, _ in models],
               "test_windows": len(X), "test_videos": sorted(meta["video"].unique()),
               "per_seed": records, "mean_std": {k: [round(m, 2), round(s, 2)] for k, (m, s) in stats.items()},
               "confused_pairs": pairs,
               "shortcut": shortcut.groupby("removed_hand")[["slice_before_%", "slice_after_%", "changed_%"]]
                                   .mean().round(1).to_dict(orient="index") if len(shortcut) else {}}
    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False, default=float)
    return summary, stats, vids, shortcut, classes


def main():
    parser = argparse.ArgumentParser(description="최종 모델(p3 --final)을 테스트 영상으로 한 번 평가한다")
    parser.add_argument("--run", required=True, help="p3 --final의 실행 이름 (예: gru_base_wrist_final)")
    parser.add_argument("--note", default="", help="실험 표에 남길 메모")
    parser.add_argument("--overwrite", action="store_true", help="이미 본 테스트 결과를 지우고 다시 평가한다")
    args = parser.parse_args()

    run_dir = RUNS_DIR / args.run
    out_dir = run_dir / "test"
    if out_dir.exists() and not args.overwrite:
        raise SystemExit(f"[오류] {P3.rel(out_dir)} 가 이미 있습니다. 테스트는 한 번만 봅니다. "
                         "다시 보려면 --overwrite를 붙이고 그 이유를 적어 두세요.")
    with open(run_dir / "summary.json", encoding="utf-8") as f:
        final = json.load(f)
    dataset_dir = DATASET_DIR / final["dataset"]["name"]
    cfg = A.load_config(dataset_dir)
    if cfg.get("created") != final["dataset"].get("created"):
        print(f"  [경고] 데이터셋 '{cfg['name']}'이 최종 모델을 학습한 뒤에 다시 만들어졌습니다 "
              f"({final['dataset'].get('created')} -> {cfg.get('created')}). 테스트 구간은 지금 데이터셋 기준입니다.")

    start = time.time()
    summary, stats, vids, shortcut, classes = evaluate(run_dir, dataset_dir, out_dir)

    ns = SimpleNamespace(data=final["dataset"]["name"], model=final["model"], seeds=final["seeds"],
                         epochs=final["epochs"], lr=final["lr"], batch=final["batch"],
                         dropout=final.get("dropout", 0.0), hand_drop=final.get("hand_drop", 0.0))
    row = P3.base_row(f"{args.run}_test", "test", ns, cfg, final["params"])
    row.update({"test_windows": summary["test_windows"], "test_videos": len(summary["test_videos"])})
    for key in ("test_acc", "test_balanced_acc", "test_video_acc"):
        row[f"{key}_%"], row[f"{key}_std"] = round(stats[key][0], 2), round(stats[key][1], 2)
    for c in classes:
        row[f"acc_{c}_%"] = round(stats[f"acc_{c}"][0], 1)
    row["top_confusion"] = "; ".join(f"{p['true']}->{p['pred']} {p['rate_%']}%" for p in summary["confused_pairs"])
    if "right" in summary["shortcut"]:
        row["shortcut_right_removed_to_slice_%"] = summary["shortcut"]["right"]["slice_after_%"]
    row["note"] = args.note
    P3.append_experiment(row, args.overwrite)

    n_vid = len(summary["test_videos"])
    print(f"===== '{args.run}' 테스트 결과 (영상 {n_vid}개, 구간 {summary['test_windows']}개, "
          f"시드 {len(summary['seeds'])}개 평균 ± 표준편차) =====")
    print(f"  구간 단위 정확도       {A.fmt(*stats['test_acc'])}%")
    print(f"  클래스 평균 정확도     {A.fmt(*stats['test_balanced_acc'])}%")
    print(f"  영상 단위 정확도       {A.fmt(*stats['test_video_acc'])}%   ({n_vid}개 중 {stats['test_videos_correct'][0]:.1f}개)")
    print("  클래스별: " + ", ".join(f"{c} {stats[f'acc_{c}'][0]:.1f}%" for c in classes))
    if summary["confused_pairs"]:
        print("  많이 헷갈린 쌍: " + ", ".join(f"{p['true']}->{p['pred']} {p['rate_%']}%" for p in summary["confused_pairs"]))
    print("  영상마다 (시드 확률 평균):")
    for _, r in vids.iterrows():
        print(f"    {r['video']:18s} {r['windows']:3d}구간 | 구간 정확도 {r['window_acc'] * 100:5.1f}% | 판정 {r['pred']} "
              f"({r['confidence']:.2f}), 맞힌 시드 {r['seeds_correct']}/{len(summary['seeds'])}"
              + ("" if r["correct"] else "  <- 틀림"))
    if len(shortcut):
        print(f"  지름길 확인 (썰기가 아닌 구간에서 손 하나를 지우면 썰기로 바뀌는 비율, 시드 평균):")
        for hand, g in shortcut.groupby("removed_hand", sort=False):
            print(f"    {hand} 손 지움: {g['windows'].iloc[0]}구간, 썰기 예측 {g['slice_before_%'].mean():.1f}% -> "
                  f"{g['slice_after_%'].mean():.1f}%")
    print(f"\n결과 -> {P3.rel(out_dir)}/   실험 기록 -> results/experiments.csv  [{time.time() - start:.0f}초]")


if __name__ == "__main__":
    main()
