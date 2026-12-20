"""
p2_create_dataset.py
후처리한 손 키포인트를 모델 입력 구간으로 자르고 학습·검증·테스트 데이터셋을 만든다.
(실행 순서: p1 -> p1_2 -> p2 -> p3 -> p4)

입력:  data/processed[_<src>]/<클래스>/*.npz        학습·검증용 (세션 A, B)
       data/processed_test[_<src>]/<클래스>/*.npz   테스트용 (세션 C). 없으면 건너뛴다
       data/trim.csv                                영상마다 남길 부분 (config.TRIM_CSV)
출력:  data/dataset/<이름>/
         X_train.npy (N, 구간 길이, 128)   y_train.npy   meta_train.csv
         X_val.npy                         y_val.npy     meta_val.csv
         X_test.npy                        y_test.npy    meta_test.csv     테스트 영상이 있을 때
         X_holdout.npy                     y_holdout.npy meta_holdout.csv  --split-by window일 때만
         norm_stats.npz       학습 데이터로 계산한 평균·표준편차 (p4, p5도 같은 값을 쓴다)
         videos.csv           영상마다 분할(train/val/test), 세션, 각도, 사람, 남긴 부분(초), 남긴 구간 수, 버린 구간 수
         dataset_summary.csv  분할·클래스별 영상 수, 구간 수, 버린 구간 수
         config.json          이 데이터셋을 만든 설정

한 프레임의 입력 (128개)
  손 2개 x 관절 21개 x 좌표 3개 = 126   (0번 칸 = 오른손, 1번 칸 = 왼손)
  + 손마다 검출 표시 1개 = 2            (1 = 그 프레임에 손 좌표가 있음, 0 = 없음)

trim.csv (한 줄 = 남길 부분 하나, 한 영상에 여러 줄 가능)
  video,start_sec,end_sec,source,memo
  slice_A_top_01,1.5,31.0,당근_썰기.MOV,1구간
  slice_A_top_01,33.0,45.3,당근_썰기.MOV,2구간 (31~33초 재료 정리 뺌)
  video, start_sec, end_sec만 읽는다. source(원래 파일 이름)와 memo는 기록용이다.
  trim.csv에 없는 영상은 앞뒤를 config.EDGE_TRIM_SEC(2초)씩 잘라 낸다.

처리 순서와 이유
  0) 남길 부분 고르기: 녹화 버튼을 누르고 끄는 손동작, 동작 사이에 멈춘 시간은 라벨과 다른 동작이라 뺀다.
     자르기는 p1_2의 필터를 영상 전체에 건 다음에 한다. 필터를 먼저 걸어야 자른 경계에서 필터가 흔들리지 않는다.
  1) 구간 자르기: 남길 부분마다 따로, 구간 길이(기본 30프레임 = 1초)씩, 간격(기본 15프레임)마다 자른다.
     남길 부분끼리 이어 붙이지 않는다. 이어 붙이면 뺀 시간의 앞뒤가 붙은, 실제로는 없던 움직임이 생긴다.
  2) 손이 없는 구간 버리기: 두 손이 모두 없는 프레임이 MAX_MISSING(30%)을 넘으면 버린다.
     동작 정보가 거의 없는 구간으로 학습하거나 평가하지 않기 위해서다.
  3) 학습·검증 분할: 영상 단위로 클래스마다 20%를 검증으로 (config.VAL_RATIO, SPLIT_SEED).
     구간 단위로 나누면 15프레임씩 겹치는 이웃 구간이 학습과 검증에 나뉘어 들어가 검증 정확도가 부풀려진다.
     분할은 영상 이름과 시드로만 정해지므로, 설정이 다른 비교 실험도 모두 같은 영상으로 검증한다.
  4) 정규화: 학습 구간으로만 평균·표준편차를 구해 z-score. 검증·테스트에도 같은 값을 쓴다.
  5) 빈 값: 정규화한 뒤 NaN(손이 없는 프레임)을 0(= 학습 평균)으로 채운다.
     정규화 전에 0을 넣으면 화면 왼쪽 위 (0, 0) 위치로 읽히기 때문이다. 손이 없었다는 사실은 검출 표시로 남긴다.

실행:  python scripts/p2_create_dataset.py                        기본 데이터셋 (이름: base)

       비교 실험용 (이름을 주지 않으면 설정에 따라 자동으로 붙는다)
       --split-by window   비교 실험 A: 구간 단위로 분할 (이름: base_window)
       --src nofilter      비교 실험 B: p1_2 --tag nofilter 결과로 (이름: base_nofilter)
       --src nofill        비교 실험 C: p1_2 --tag nofill 결과로 (이름: base_nofill)
       --features world    비교 실험 D: 3D 좌표 (이름: base_world)
       --features wrist    비교 실험 D: 손목 기준 상대 좌표 (이름: base_wrist)
       --seq-length 60     비교 실험 E: 구간 60프레임 (이름: base_seq60)
       --no-trim           비교 실험 F: 자르지 않고 영상 전체 (이름: base_notrim)
       --edge-trim 1       trim.csv에 없는 영상의 앞뒤를 1초씩 (기본 2초) (이름: base_edge1)

--split-by window의 검증 방법
  학습 영상의 구간을 무작위로 80:20으로 나눠 학습(train)과 검증(val)으로 쓴다. 이 검증 정확도가 "부풀려진 값"이다.
  영상 단위 분할에서 검증으로 빼 둔 영상은 holdout으로 따로 저장한다. p3는 같은 모델을 holdout으로도 평가해서,
  두 정확도의 차이(= 정보 누수로 부풀려진 만큼)를 보여 준다.
"""
import argparse
import json
import sys
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
from config import (CLASSES, DATASET_DIR, EDGE_TRIM_SEC, HAND_SLOTS, NUM_LANDMARKS, ROOT, SEQ_LENGTH,
                    SPLIT_DIRS, SPLIT_SEED, STRIDE, TRIM_CSV, VAL_RATIO, with_tag)

MAX_MISSING = 0.3            # 두 손이 모두 없는 프레임이 이 비율을 넘는 구간은 버린다
FEATURES = ["image", "world", "wrist"]
COORDS_PER_HAND = NUM_LANDMARKS * 3                      # 63
NUM_COORDS = len(HAND_SLOTS) * COORDS_PER_HAND           # 126
NUM_FEATURES = NUM_COORDS + len(HAND_SLOTS)              # 128


def rel(path):
    try:
        return Path(path).resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


# ---------------------------------------------------------------- 영상 정보

def parse_video_name(stem, label):
    """
    파일 이름 규칙: <클래스>_<세션>_<각도>_<번호>[_<사람>]   예) slice_A_top_01, stir_C_45_02_friend
    유튜브 영상:    <클래스>_yt_<영상 ID>                      (p1 --youtube가 붙인 이름)
    규칙에 맞지 않으면 '?'로 채우고 경고한다.
    """
    parts = stem.split("_")
    info = {"session": "?", "angle": "?", "take": "?", "person": "me"}
    if len(parts) >= 3 and parts[1] == "yt":
        info.update(session="yt", take="_".join(parts[2:]), person="yt")
    elif len(parts) >= 4:
        info.update(session=parts[1], angle=parts[2], take=parts[3],
                    person="_".join(parts[4:]) or "me")
    else:
        print(f"  [경고] {label}/{stem}: 파일 이름이 '클래스_세션_각도_번호[_사람]' 규칙에 맞지 않습니다")
    if parts[0] != label:
        print(f"  [경고] {label}/{stem}: 파일 이름의 클래스({parts[0]})와 폴더({label})가 다릅니다. 라벨을 확인하세요")
    return info


def find_processed(split, src):
    """processed 폴더에서 CLASSES에 있는 클래스의 영상만 찾는다. (mixed 같은 연속 영상 폴더는 p5에서 쓴다)"""
    folder = with_tag(SPLIT_DIRS[split]["processed"], src)
    if not folder.exists():
        return folder, []
    paths = []
    for class_dir in sorted(p for p in folder.iterdir() if p.is_dir()):
        if class_dir.name not in CLASSES:
            print(f"  [안내] {rel(class_dir)}: 클래스 목록에 없는 폴더라서 데이터셋에 넣지 않습니다")
            continue
        paths += sorted(class_dir.glob("*.npz"))
    return folder, paths


# ---------------------------------------------------------------- 남길 부분 (trim.csv)

def load_trim(path):
    """trim.csv -> {영상 이름: [(시작초, 끝초), ...]} 시작 순서대로. 파일이 없으면 빈 dict (모든 영상을 앞뒤만 자른다)"""
    if not path.exists():
        print(f"[자르기] {rel(path)} 이 없어서 모든 영상의 앞뒤만 잘라 냅니다")
        return {}
    df = pd.read_csv(path, encoding="utf-8-sig")
    missing = {"video", "start_sec", "end_sec"} - set(df.columns)
    if missing:
        raise SystemExit(f"[오류] {rel(path)}에 {sorted(missing)} 열이 없습니다")
    trims = {}
    for i, r in df.iterrows():
        name, s, e = str(r["video"]).strip(), float(r["start_sec"]), float(r["end_sec"])
        if not 0 <= s < e:           # NaN(빈 칸)도 여기서 걸린다
            raise SystemExit(f"[오류] {rel(path)} {i + 2}번째 줄 ({name}): 시작 {s}초, 끝 {e}초가 잘못됐습니다")
        trims.setdefault(name, []).append((s, e))
    for name, ranges in trims.items():
        ranges.sort()
        for (s0, e0), (s1, e1) in zip(ranges, ranges[1:]):
            if s1 < e0:
                print(f"  [경고] {rel(path)}: {name}의 {s0}~{e0}초와 {s1}~{e1}초가 겹칩니다 (같은 프레임이 두 번 들어감)")
    return trims


def keep_ranges(name, n_frames, fps, trims, args):
    """
    영상에서 남길 프레임 범위 [(시작, 끝), ...] (끝 프레임은 포함하지 않음)와 범위를 정한 방법.
      --no-trim이면 영상 전체, trim.csv에 있으면 그 범위, 없으면 앞뒤를 --edge-trim초씩 뺀 범위
    """
    if args.no_trim:
        return [(0, n_frames)], "none"
    if name in trims:
        duration = n_frames / fps
        ranges = []
        for s, e in trims[name]:
            if e > duration + 0.5:
                print(f"  [경고] {name}: trim.csv의 끝 {e}초가 영상 길이 {duration:.1f}초보다 깁니다. 영상 끝까지만 씁니다")
            ranges.append((max(0, int(round(s * fps))), min(n_frames, int(round(e * fps)))))
        return ranges, "trim.csv"
    cut = int(round(args.edge_trim * fps))
    print(f"  [안내] {name}: trim.csv에 없어서 앞뒤를 {args.edge_trim:g}초씩 잘라 냅니다")
    return [(cut, n_frames - cut)], f"edge {args.edge_trim:g}s"


# ---------------------------------------------------------------- 구간 만들기

def frame_coords(data, features):
    """
    프레임마다 좌표 126개 (T, 126). 손이 없는 프레임은 NaN.
      image: 화면 좌표 (x, y는 0~1, z는 손목 기준 깊이). 손 전체의 이동이 남는다
      world: 3D 좌표 (미터, 손 중심이 원점). 손 모양만 남고 손 전체의 이동은 없다
      wrist: 화면 좌표에서 관절 1~20은 손목 기준 상대 위치. 손목은 구간마다 구간 평균 위치를 뺀다 (make_windows)
             -> 도마·냄비가 화면 어디에 있든 같은 동작이면 같은 숫자가 되게 한다
    """
    if features == "world":
        coords = data["world"].astype(np.float32)
    else:
        coords = data["image"].astype(np.float32)
        if features == "wrist":
            coords = coords.copy()
            coords[:, :, 1:] -= coords[:, :, :1]
    return coords.reshape(len(coords), NUM_COORDS)


def wrist_columns():
    """126개 좌표 중 손목(0번 관절) x, y, z의 위치"""
    return np.concatenate([np.arange(3) + h * COORDS_PER_HAND for h in range(len(HAND_SLOTS))])


def make_windows(coords, valid, fps, seq_length, stride, max_missing, features, offset=0):
    """
    coords (T,126), valid (T,2) -> 남긴 구간의 좌표 (n, L, 126), 검출 표시 (n, L, 2), 구간 정보 목록, 버린 구간 수
    offset: coords가 원래 영상의 몇 번째 프레임부터인지. 구간 정보의 시작 프레임·초를 원래 영상 기준으로 적는다
    """
    xs, masks, infos, dropped = [], [], [], 0
    for start in range(0, len(coords) - seq_length + 1, stride):
        end = start + seq_length
        v = valid[start:end]
        no_hand = float((~v.any(axis=1)).mean())
        if no_hand > max_missing:
            dropped += 1
            continue
        x = coords[start:end].copy()
        if features == "wrist":
            cols = wrist_columns()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)       # 한 손이 구간 내내 없으면 평균이 NaN (그대로 둔다)
                x[:, cols] -= np.nanmean(x[:, cols], axis=0)
        xs.append(x)
        masks.append(v.astype(np.float32))
        infos.append({
            "start_frame": offset + start,
            "start_sec": round((offset + start) / fps, 2),
            "no_hand_%": round(no_hand * 100, 1),
            "both_hands_%": round(float(v.all(axis=1).mean()) * 100, 1),
            "right_valid_%": round(float(v[:, 0].mean()) * 100, 1),
            "left_valid_%": round(float(v[:, 1].mean()) * 100, 1),
        })
    return xs, masks, infos, dropped


def load_video(path, args, trims):
    with np.load(path) as d:
        data = {k: d[k] for k in d.files}
    label = path.parent.name
    fps = float(data["fps"])
    coords = frame_coords(data, args.features)
    valid = data["valid"].astype(bool)
    ranges, trim_mode = keep_ranges(path.stem, len(coords), fps, trims, args)
    xs, masks, infos, dropped = [], [], [], 0
    for seg, (s, e) in enumerate(ranges):         # 남길 부분마다 따로 자른다 (이어 붙이지 않음)
        if e - s < args.seq_length:
            print(f"  [경고] {label}/{path.stem}: {s / fps:.1f}~{e / fps:.1f}초는 구간 길이"
                  f"({args.seq_length}프레임)보다 짧아서 구간을 하나도 만들지 못합니다")
            continue
        seg_x, seg_m, seg_info, seg_drop = make_windows(coords[s:e], valid[s:e], fps, args.seq_length, args.stride,
                                                        args.max_missing, args.features, offset=s)
        for info in seg_info:
            info["segment"] = seg
        xs += seg_x
        masks += seg_m
        infos += seg_info
        dropped += seg_drop
    video = {"label": label, "video": path.stem, **parse_video_name(path.stem, label),
             "frames": len(coords), "fps": round(fps, 2), "trim": trim_mode,
             "kept_ranges": ";".join(f"{s / fps:.2f}-{e / fps:.2f}" for s, e in ranges),
             "kept_sec": round(sum(max(0, e - s) for s, e in ranges) / fps, 1),
             "windows": len(xs), "dropped_windows": dropped,
             "cutoff_hz": float(data.get("cutoff_hz", np.nan)), "max_gap": int(data.get("max_gap", -1))}
    for info in infos:
        info.update({k: video[k] for k in ("video", "label", "session", "angle", "person")})
    return video, xs, masks, infos


# ---------------------------------------------------------------- 분할과 정규화

def split_videos(videos, rng):
    """클래스마다 영상의 VAL_RATIO만큼을 검증으로. 영상 이름 순으로 정렬한 뒤 섞으므로 같은 시드면 항상 같은 분할"""
    val = set()
    for cls in CLASSES:
        names = sorted(v["video"] for v in videos if v["label"] == cls)
        if not names:
            continue
        if len(names) < 2:
            raise SystemExit(f"[오류] '{cls}' 클래스의 학습용 영상이 {len(names)}개입니다. "
                             f"학습과 검증으로 나누려면 클래스마다 영상이 2개 이상 필요합니다.")
        n_val = min(max(1, round(len(names) * VAL_RATIO)), len(names) - 1)
        val.update(names[i] for i in rng.permutation(len(names))[:n_val])
    return val


def stack(items, idx):
    """영상별 구간 목록에서 idx에 해당하는 구간들을 꺼내 하나로 쌓는다"""
    xs = np.stack([items["x"][i] for i in idx]) if idx else np.zeros((0, 1, NUM_COORDS), np.float32)
    ms = np.stack([items["mask"][i] for i in idx]) if idx else np.zeros((0, 1, len(HAND_SLOTS)), np.float32)
    meta = pd.DataFrame([items["info"][i] for i in idx])
    y = np.array([CLASSES.index(items["info"][i]["label"]) for i in idx], dtype=np.int64)
    return xs, ms, y, meta


def normalize(coords, masks, mean, std):
    """z-score 정규화 -> NaN을 0(= 학습 평균)으로 -> 검출 표시 2개를 붙여 (n, L, 128)"""
    x = (coords - mean) / std
    x = np.nan_to_num(x, nan=0.0)
    return np.concatenate([x, masks], axis=2).astype(np.float32)


def auto_name(args):
    parts = ["base"]
    if args.src:
        parts.append(args.src)
    if args.features != "image":
        parts.append(args.features)
    if args.seq_length != SEQ_LENGTH:
        parts.append(f"seq{args.seq_length}")
    if args.stride != STRIDE:
        parts.append(f"stride{args.stride}")
    if args.max_missing != MAX_MISSING:
        parts.append(f"miss{int(args.max_missing * 100)}")
    if args.no_trim:
        parts.append("notrim")
    elif args.edge_trim != EDGE_TRIM_SEC:
        parts.append(f"edge{args.edge_trim:g}")
    if args.split_by != "video":
        parts.append(args.split_by)
    return "_".join(parts)


# ---------------------------------------------------------------- 실행

def build(args):
    name = args.name or auto_name(args)
    out_dir = DATASET_DIR / name
    rng = np.random.default_rng(SPLIT_SEED)

    train_folder, train_paths = find_processed("train", args.src)
    print(f"[학습·검증] {rel(train_folder)}/ 에서 영상 {len(train_paths)}개")
    if not train_paths:
        raise SystemExit("[오류] 학습용 후처리 파일이 없습니다. p1, p1_2를 먼저 실행하세요."
                         + (f" (--src {args.src}이면 p1_2 --tag {args.src}도 필요합니다)" if args.src else ""))

    trims = {} if args.no_trim else load_trim(TRIM_CSV)

    # 영상마다 구간을 만든다
    videos, items = [], {"x": [], "mask": [], "info": [], "video": []}
    for path in train_paths:
        video, xs, masks, infos = load_video(path, args, trims)
        videos.append(video)
        items["x"] += xs
        items["mask"] += masks
        items["info"] += infos
        items["video"] += [video["video"]] * len(xs)

    val_videos = split_videos(videos, rng)
    for v in videos:
        v["split"] = "val" if v["video"] in val_videos else "train"

    train_idx = [i for i, v in enumerate(items["video"]) if v not in val_videos]
    val_idx = [i for i, v in enumerate(items["video"]) if v in val_videos]
    holdout_idx = None
    if args.split_by == "window":
        # 학습 영상의 구간을 클래스마다 무작위로 80:20 -> train / val(부풀려진 검증). 검증 영상은 holdout
        holdout_idx = val_idx
        new_train, new_val = [], []
        for cls in CLASSES:
            idx = [i for i in train_idx if items["info"][i]["label"] == cls]
            if not idx:
                continue
            perm = rng.permutation(len(idx))
            n_val = min(max(1, round(len(idx) * VAL_RATIO)), len(idx) - 1)
            new_val += sorted(idx[j] for j in perm[:n_val])
            new_train += sorted(idx[j] for j in perm[n_val:])
        train_idx, val_idx = new_train, new_val

    sets = {"train": stack(items, train_idx), "val": stack(items, val_idx)}
    if holdout_idx is not None:
        sets["holdout"] = stack(items, holdout_idx)
    if len(sets["train"][2]) == 0 or len(sets["val"][2]) == 0:
        raise SystemExit("[오류] 학습 또는 검증 구간이 하나도 없습니다. 영상 길이와 손 검출률을 확인하세요.")

    # 테스트 (세션 C)
    test_folder, test_paths = find_processed("test", args.src)
    if test_paths:
        print(f"[테스트] {rel(test_folder)}/ 에서 영상 {len(test_paths)}개")
        t_items = {"x": [], "mask": [], "info": []}
        for path in test_paths:
            video, xs, masks, infos = load_video(path, args, trims)
            video["split"] = "test"
            videos.append(video)
            t_items["x"] += xs
            t_items["mask"] += masks
            t_items["info"] += infos
        sets["test"] = stack(t_items, list(range(len(t_items["x"]))))
    else:
        print(f"[테스트] {rel(test_folder)}/ 에 영상이 없어서 테스트 세트는 만들지 않습니다")

    # trim.csv에 적었는데 영상이 없는 이름 = 오타일 가능성이 크다 (그 영상은 앞뒤만 잘린다)
    unknown = sorted(set(trims) - {v["video"] for v in videos})
    if unknown:
        print(f"  [경고] trim.csv에 있지만 영상을 찾지 못한 이름 {len(unknown)}개: {', '.join(unknown)} (이름 오타?)")

    # 정규화: 학습 구간으로만 평균·표준편차를 구한다
    flat = sets["train"][0].reshape(-1, NUM_COORDS)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mean = np.nanmean(flat, axis=0)
        std = np.nanstd(flat, axis=0)
    never_seen = np.isnan(mean)
    if never_seen.any():
        print(f"  [경고] 학습 데이터에서 한 번도 값이 없던 좌표가 {never_seen.sum()}개 있습니다 (한 손이 전혀 안 잡힘?)")
    mean = np.where(never_seen, 0.0, mean).astype(np.float32)
    std = np.where(np.isnan(std) | (std < 1e-6), 1.0, std).astype(np.float32)

    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*_holdout.*"):      # 같은 이름으로 다시 만들 때 예전 holdout이 남지 않게
        old.unlink()
    for split, (coords, masks, y, meta) in sets.items():
        X = normalize(coords, masks, mean, std)
        meta.insert(0, "y", y)
        np.save(out_dir / f"X_{split}.npy", X)
        np.save(out_dir / f"y_{split}.npy", y)
        meta.to_csv(out_dir / f"meta_{split}.csv", index_label="index", encoding="utf-8-sig")
    np.savez(out_dir / "norm_stats.npz", mean=mean, std=std)

    # 요약
    vdf = pd.DataFrame(videos)
    vdf.to_csv(out_dir / "videos.csv", index=False, encoding="utf-8-sig")
    # 데이터셋의 분할이 어느 영상에서 왔는지. 구간 단위 분할에서는 train과 val이 모두 학습 영상에서 나온다
    video_split = {"train": "train", "val": "val" if args.split_by == "video" else "train",
                   "holdout": "val", "test": "test"}
    rows = []
    for split, (_, _, y, _) in sets.items():
        for c, cls in enumerate(CLASSES):
            vids = vdf[(vdf["split"] == video_split[split]) & (vdf["label"] == cls)]
            shared = args.split_by == "window" and split == "val"     # 버린 구간은 train 줄에만 센다
            rows.append({"split": split, "label": cls, "videos": len(vids), "windows": int((y == c).sum()),
                         "dropped_windows": "" if shared else int(vids["dropped_windows"].sum())})
    summary = pd.DataFrame(rows)
    summary.to_csv(out_dir / "dataset_summary.csv", index=False, encoding="utf-8-sig")

    cutoffs = sorted(set(vdf["cutoff_hz"].round(2)))
    gaps = sorted(set(vdf["max_gap"]))
    config = {
        "name": name, "created": datetime.now().isoformat(timespec="seconds"),
        "src": args.src or "", "features": args.features, "split_by": args.split_by,
        "seq_length": args.seq_length, "stride": args.stride, "max_missing": args.max_missing,
        "trim": {"no_trim": args.no_trim, "trim_csv": "" if args.no_trim else rel(TRIM_CSV),
                 "edge_trim_sec": None if args.no_trim else args.edge_trim,
                 "note": "영상마다 실제로 남긴 범위는 videos.csv의 kept_ranges(초)"},
        "val_ratio": VAL_RATIO, "split_seed": SPLIT_SEED,
        "classes": CLASSES, "num_features": NUM_FEATURES,
        "feature_layout": "hand slot(right, left) x 21 joints x (x, y, z), then detection mask(right, left)",
        "postprocess_cutoff_hz": cutoffs, "postprocess_max_gap": gaps,
        "shapes": {split: list(np.load(out_dir / f"X_{split}.npy", mmap_mode="r").shape) for split in sets},
    }
    with open(out_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)

    # 화면 출력
    print(f"\n데이터셋 '{name}' -> {rel(out_dir)}/")
    print(f"  설정: 좌표 {args.features}, 구간 {args.seq_length}프레임 / 간격 {args.stride}, "
          f"분할 {args.split_by} 단위, 후처리 기준 {cutoffs}Hz / 최대 끊김 {gaps}프레임")
    modes = vdf["trim"].value_counts()
    print(f"  남길 부분: " + ", ".join(f"{k} 영상 {n}개" for k, n in modes.items())
          + f" (남긴 길이 {vdf['kept_sec'].sum():.0f}초 / 전체 {(vdf['frames'] / vdf['fps']).sum():.0f}초)")
    table = summary.pivot(index="label", columns="split", values="windows").reindex(index=CLASSES, columns=list(sets))
    print("  분할·클래스별 구간 수:")
    print("    " + table.to_string().replace("\n", "\n    "))
    for split in sets:
        print(f"  X_{split}: {config['shapes'][split]}")
    dropped = vdf.groupby("split")["dropped_windows"].sum()
    names = {"train": "학습 영상", "val": "검증 영상" if args.split_by == "video" else "holdout 영상",
             "test": "테스트 영상"}
    print("  손이 없어서 버린 구간: " + ", ".join(
        f"{names[k]} {dropped[k]}개" for k in ("train", "val", "test") if k in dropped))
    if args.split_by == "window":
        print("  [안내] 구간 단위 분할입니다. val은 학습 영상에서 떼어 낸 구간(부풀려진 검증), "
              "holdout은 학습에 쓰지 않은 영상입니다.")
    print(f"\n다음 단계: python scripts/p3_train_mlp.py --data {name}")


def main():
    parser = argparse.ArgumentParser(description="손 키포인트 -> 모델 입력 구간 데이터셋")
    parser.add_argument("--name", help="데이터셋 이름 (기본: 설정에 따라 자동, 예) base, base_world)")
    parser.add_argument("--src", help="p1_2 --tag로 만든 후처리 결과를 쓴다 (예: nofilter)")
    parser.add_argument("--features", choices=FEATURES, default="image",
                        help="image: 화면 좌표 (기본), world: 3D 좌표, wrist: 손목 기준 상대 좌표")
    parser.add_argument("--seq-length", type=int, default=SEQ_LENGTH, help=f"구간 길이(프레임) (기본 {SEQ_LENGTH})")
    parser.add_argument("--stride", type=int, default=STRIDE, help=f"구간 간격(프레임) (기본 {STRIDE})")
    parser.add_argument("--max-missing", type=float, default=MAX_MISSING,
                        help=f"두 손이 모두 없는 프레임이 이 비율을 넘으면 구간을 버린다 (기본 {MAX_MISSING})")
    parser.add_argument("--split-by", choices=["video", "window"], default="video",
                        help="video: 영상 단위 분할 (기본), window: 구간 단위 분할 (비교 실험 A)")
    parser.add_argument("--no-trim", action="store_true",
                        help="trim.csv와 앞뒤 자르기를 쓰지 않고 영상 전체를 쓴다 (비교 실험 F)")
    parser.add_argument("--edge-trim", type=float, default=EDGE_TRIM_SEC,
                        help=f"trim.csv에 없는 영상의 앞뒤를 자를 길이(초) (기본 {EDGE_TRIM_SEC})")
    build(parser.parse_args())


if __name__ == "__main__":
    main()
