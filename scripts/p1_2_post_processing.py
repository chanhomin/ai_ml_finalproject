"""
p1_2_post_processing.py
p1에서 뽑은 손 키포인트의 문제를 고친다. (실행 순서: p1 -> p1_2 -> p2 -> p3 -> p4)

입력:  data/raw_keypoints/<클래스>/*.npz,  data/test_keypoints/<클래스>/*.npz
출력:  data/processed/<클래스>/*.npz,      data/processed_test/<클래스>/*.npz
       각 출력 폴더의 postprocess_summary.csv

단계별로 해결하려는 문제
  0) 손 칸 바로잡기 (fix_hand_slots)
     문제: MediaPipe는 오른손/왼손을 프레임마다 따로 판단해서 가끔 틀린다. 같은 손을 두 번(왼손과 오른손으로) 잡기도 한다.
           예) slice_B_top_01: 양파를 잡은 왼손을 오른손 칸에 넣은 프레임 25.6%, 두 번 잡은 프레임 7.1% (남길 부분 기준)
     방법: 두 칸의 관절이 거의 겹치면 하나만 남긴다. 프레임을 따라 손목 위치로 손을 이어 "손 줄기"를 만들고,
           줄기마다 MediaPipe의 판단을 확신도로 가중 투표해 칸을 정한다. 몇 프레임 틀린 판단은 줄기의 다수결로 바로잡힌다.
  1) 짧은 끊김 이어 붙이기
     문제: 칼·국자를 쥔 손가락이 가려지면 손이 몇 프레임 동안 검출되지 않는다.
     방법: MAX_GAP 프레임 이하로 끊긴 구간은 끊기기 직전 위치와 다시 잡힌 직후 위치를 직선으로 잇는다.
  2) 긴 끊김은 채우지 않기
     문제: 길게 끊긴 구간을 채우면 실제로 없던 움직임을 지어내게 된다.
     방법: 좌표는 NaN, valid=False로 남긴다. 손이 너무 많이 빠진 구간은 p2에서 걸러낸다.
  3) 떨림 제거
     문제: 손이 가만히 있어도 키포인트가 프레임마다 조금씩 흔들린다.
     방법: 3차 과제와 같은 버터워스 저역 통과 필터(filtfilt)를, 끊기지 않은 구간마다 따로 적용한다.
     기준 주파수(CUTOFF_HZ)는 썰기처럼 빠른 동작의 움직임보다 높아야 동작이 지워지지 않는다.
     요약 표의 dominant_hz(영상마다 손목이 가장 크게 움직이는 주파수)를 보고 정한다.
  4) 30fps로 맞추기 (resample_to_fps)
     문제: 모델은 30프레임 = 1초로 배운다. 24fps 영상(예: slice_C_top_02_p2)을 그대로 쓰면 30프레임이 1.25초가 되어
           같은 동작이 1.25배 빠르게 보인다.
     방법: fps가 config.FPS와 FPS_TOLERANCE보다 크게 다른 영상만, 위 단계를 원래 fps에서 마친 뒤 시간축을 config.FPS로 다시 맞춘다.
           새 프레임의 좌표는 앞뒤 원래 프레임 사이를 직선으로 채운다. 앞뒤 중 하나라도 손이 없으면 새 프레임도 손 없음(NaN)으로 둔다.
           참/거짓 표시(detected, slot_fixed 등)는 가장 가까운 원래 프레임 값을 쓴다.
     주의: 1)의 MAX_GAP과 손 칸 바로잡기의 LINK_GAP은 원래 fps의 프레임 수다 (24fps에서 5프레임 = 0.21초).

실행:  python scripts/p1_2_post_processing.py              학습·테스트 모두 (기본 설정)

       비교 실험용: --tag를 주면 data/processed_<tag>/ 에 따로 저장해서 기본 결과를 덮어쓰지 않는다.
       python scripts/p1_2_post_processing.py --cutoff 0 --tag nofilter    비교 실험 B: 떨림 제거 없이
       python scripts/p1_2_post_processing.py --max-gap 0 --tag nofill     비교 실험 C: 끊김을 채우지 않고
       python scripts/p1_2_post_processing.py --no-slot-fix --tag noslotfix   손 칸을 바로잡지 않고
       그 다음 p2에서 --src nofilter (또는 nofill, noslotfix)로 데이터셋을 만든다.

출력 .npz에 추가되는 배열 (나머지는 p1의 .npz와 같음. image·world·detected·handedness_score는 후처리된 값으로 바뀜)
  valid         (T,2)  후처리 뒤 좌표가 있는 프레임 (검출됐거나 이어 붙인 프레임)
  filled        (T,2)  이어 붙여서 채운 프레임
  detected_raw  (T,2)  p1이 저장한 그대로의 검출 표시 (칸을 바로잡기 전)
  slot_fixed    (T,)   손 칸을 바로잡은 프레임 (두 번 잡은 손을 하나 지웠거나, 칸을 옮긴 프레임)
  max_gap, cutoff_hz, slot_fix  이 파일을 만들 때 쓴 설정값
  fps_original, frames_original, resampled   원래 영상의 fps와 프레임 수, 30fps로 맞췄는지
                (맞춘 파일은 fps가 config.FPS로 바뀌고, 모든 프레임 배열의 길이가 새 프레임 수가 된다)
"""
import argparse
import csv
import itertools
import sys
from pathlib import Path

import numpy as np
from scipy.signal import butter, detrend, filtfilt

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
from config import FPS, HAND_SLOTS, ROOT, SPLIT_DIRS, with_tag

# ---- 후처리 설정값 (파일럿 영상으로 확정한다) ----
MAX_GAP = 5          # 이 프레임 수(30fps에서 약 0.17초) 이하로 끊긴 구간만 이어 붙인다
CUTOFF_HZ = 8.0      # 떨림 제거 기준 주파수. dominant_hz를 보고 확정한다
FILTER_ORDER = 2

# ---- 손 칸 바로잡기 (거리는 화면 비율: x는 너비, y는 높이로 나눈 값) ----
DUP_DIST = 0.05      # 두 칸의 관절 21개 평균 거리가 이보다 작으면 같은 손을 두 번 잡은 것으로 본다
LINK_DIST = 0.12     # 손목이 이 거리 안에서 이어지면 같은 손으로 본다 (30fps에서 빠른 뒤집기도 한 프레임에 0.07 정도)
LINK_GAP = 5         # 이 프레임 수까지 끊겼다가 다시 잡혀도 같은 손으로 이어 본다

# ---- 30fps로 맞추기 ----
FPS_TOLERANCE = 1.0  # fps가 config.FPS와 이보다 크게 다를 때만 맞춘다 (p1의 경고와 같은 기준. 30.003fps 같은 오차는 그대로 둔다)


def rel(path):
    """출력용: 프로젝트 폴더 기준 상대 경로"""
    try:
        return Path(path).resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


def find_runs(mask):
    """mask (T,)에서 True가 이어진 구간들의 [시작, 끝) 목록"""
    padded = np.concatenate([[False], mask, [False]]).astype(np.int8)
    diff = np.diff(padded)
    return list(zip(np.where(diff == 1)[0], np.where(diff == -1)[0]))


def fix_hand_slots(image, world, detected, score):
    """
    손 칸(0 = 오른손, 1 = 왼손)을 손의 움직임으로 다시 정한다.
      1) 두 칸의 관절이 거의 겹치는 프레임: 같은 손을 두 번 잡은 것. 확신도가 높은 쪽만 남기고, 이 프레임은 투표에서 뺀다
      2) 프레임을 따라 손목이 LINK_DIST 안에서 이어지는 검출을 하나의 "손 줄기"로 묶는다
         (한 프레임에 손이 둘이면 손목 거리의 합이 가장 작은 짝을 고른다)
      3) 줄기마다 MediaPipe의 칸 판단을 확신도로 가중 투표하고, 줄기 전체를 이긴 칸에 넣는다
      4) 한 프레임에서 두 줄기가 같은 칸이 되면, 투표 차이가 작은(덜 확실한) 줄기를 다른 칸에 넣는다
    return: image, world, detected, score (바로잡은 값), slot_fixed (T,), 요약 dict
    """
    T, n_slots = detected.shape
    dup = np.zeros(T, dtype=bool)
    frames = []                      # 프레임마다 검출 목록: (p1이 정한 칸, 손목 xy, 투표 가중치)
    for t in range(T):
        slots = [s for s in range(n_slots) if detected[t, s]]
        if len(slots) == 2:
            dist = np.nanmean(np.linalg.norm(image[t, 0, :, :2] - image[t, 1, :, :2], axis=-1))
            if dist < DUP_DIST:
                slots = [int(np.argmax(score[t]))]
                dup[t] = True
        frames.append([(s, image[t, s, 0, :2], 0.0 if dup[t] else float(score[t, s])) for s in slots])

    tracks, active = [], []          # 줄기: 마지막 손목 위치·프레임, 칸별 투표, 속한 (프레임, p1 칸)
    for t, items in enumerate(frames):
        active = [k for k in active if t - tracks[k]["last_t"] <= LINK_GAP]
        best, best_cost = (), np.inf
        for choice in itertools.product(active + [None], repeat=len(items)):
            linked = [k for k in choice if k is not None]
            if len(linked) != len(set(linked)):
                continue
            cost = 0.0
            for (_, xy, _), k in zip(items, choice):
                d = LINK_DIST if k is None else float(np.linalg.norm(xy - tracks[k]["last_xy"]))
                cost += d if d <= LINK_DIST else np.inf
            if cost < best_cost:
                best, best_cost = choice, cost
        for (s, xy, w), k in zip(items, best):
            if k is None:
                tracks.append({"votes": np.zeros(n_slots), "members": []})
                k = len(tracks) - 1
                active.append(k)
            tracks[k].update(last_xy=xy, last_t=t)
            tracks[k]["votes"][s] += w
            tracks[k]["members"].append((t, s))

    placed = {}                      # 프레임 -> [(줄기, p1 칸, 새 칸)]
    for k, tr in enumerate(tracks):
        votes = tr["votes"]
        tr["margin"] = abs(votes[0] - votes[1]) / votes.sum() if votes.sum() > 0 else 0.0
        for t, s in tr["members"]:
            new = int(np.argmax(votes)) if votes.sum() > 0 else s     # 투표가 없으면(두 번 잡힌 프레임만) 그대로
            placed.setdefault(t, []).append([k, s, new])

    out = [np.full_like(image, np.nan), np.full_like(world, np.nan),
           np.zeros_like(detected), np.zeros_like(score)]
    slot_fixed = dup.copy()
    clashes = moved = 0
    for t, lst in placed.items():
        if len(lst) == 2 and lst[0][2] == lst[1][2]:
            weaker = min(lst, key=lambda m: tracks[m[0]]["margin"])
            weaker[2] = 1 - weaker[2]
            clashes += 1
        for _, s, new in lst:
            out[0][t, new], out[1][t, new] = image[t, s], world[t, s]
            out[2][t, new], out[3][t, new] = True, score[t, s]
            if new != s:
                moved += 1
                slot_fixed[t] = True
    info = {"dup_frames": int(dup.sum()), "moved_hands": moved, "slot_clashes": clashes, "hand_tracks": len(tracks)}
    return (*out, slot_fixed, info)


def fill_short_gaps(coords, valid, max_gap=MAX_GAP):
    """
    한 손의 좌표 (T,21,3)에서 max_gap 프레임 이하로 끊긴 구간을 직선으로 채운다.
    영상 맨 앞이나 맨 뒤의 끊김은 이어 붙일 한쪽 끝이 없어서 채우지 않는다.
    return: 채운 좌표, 채운 프레임 표시 (T,)
    """
    coords = coords.copy()
    filled = np.zeros(len(valid), dtype=bool)
    for start, end in find_runs(~valid):
        if start == 0 or end == len(valid) or end - start > max_gap:
            continue
        before, after = coords[start - 1], coords[end]
        t = (np.arange(1, end - start + 1) / (end - start + 1))[:, None, None]
        coords[start:end] = before + (after - before) * t
        filled[start:end] = True
    return coords, filled


def lowpass_segments(coords, valid, cutoff_hz, fps, order=FILTER_ORDER):
    """
    한 손의 좌표 (T,21,3)에 시간축 방향 버터워스 저역 통과 필터를 건다.
    끊긴 곳을 넘어서 필터를 걸면 NaN이 퍼지므로, 끊기지 않은 구간마다 따로 건다.
    filtfilt가 쓰는 가장자리 길이보다 짧은 구간은 그대로 둔다.
    """
    if cutoff_hz <= 0:
        return coords
    if cutoff_hz >= fps / 2:
        raise ValueError(f"기준 주파수 {cutoff_hz}Hz는 fps의 절반({fps / 2:.1f}Hz)보다 작아야 합니다")
    b, a = butter(order, cutoff_hz / (fps / 2))
    padlen = 3 * max(len(a), len(b))      # filtfilt의 기본 가장자리 길이
    out = coords.copy()
    for start, end in find_runs(valid):
        if end - start > padlen:
            out[start:end] = filtfilt(b, a, coords[start:end], axis=0)
    return out


def dominant_frequency(image, valid, fps, min_seconds=2.0):
    """
    손목(0번 관절)의 화면 좌표가 가장 크게 흔들리는 주파수(Hz).
    두 손 중 더 크게 움직이는 손(보통 도구를 쥔 손)의 값을 쓴다.
    끊기지 않은 가장 긴 구간이 min_seconds보다 짧으면 믿기 어려워서 None.
    """
    best_freq, best_power = None, 0.0
    for slot in range(image.shape[1]):
        runs = find_runs(valid[:, slot])
        if not runs:
            continue
        start, end = max(runs, key=lambda r: r[1] - r[0])
        if end - start < min_seconds * fps:
            continue
        wrist = detrend(image[start:end, slot, 0, :2], axis=0)       # 천천히 옮겨 가는 움직임은 뺀다
        power = (np.abs(np.fft.rfft(wrist, axis=0)) ** 2).sum(axis=1)
        freqs = np.fft.rfftfreq(end - start, d=1 / fps)
        band = freqs >= 0.5
        peak = int(np.argmax(power[band]))
        if power[band][peak] > best_power:
            best_freq, best_power = float(freqs[band][peak]), float(power[band][peak])
    return best_freq


def resample_to_fps(arrays, fps, target_fps):
    """
    후처리를 마친 프레임 배열들의 시간축을 fps -> target_fps로 다시 맞춘다. 영상 길이(초)는 그대로다.
      새 프레임 j의 시각 = j / target_fps 초 = 원래 프레임 번호 j * fps / target_fps (소수)
      image, world: 앞뒤 원래 프레임 사이를 직선으로 채운다. 앞뒤 중 하나라도 손이 없으면 NaN
      valid:        앞뒤 원래 프레임이 모두 valid일 때만 True (원래 프레임과 시각이 딱 맞으면 그 프레임만 본다)
      detected:     가장 가까운 원래 프레임 값 (단, valid가 아니면 False), filled = valid이고 detected가 아닌 프레임
      handedness_score: 가장 가까운 원래 프레임 값 (detected가 아니면 0)
      detected_raw, slot_fixed: 가장 가까운 원래 프레임 값 (기록용)
    arrays: image (T,2,21,3), world, valid (T,2), detected, filled, handedness_score, detected_raw, slot_fixed (T,)
    return: 같은 키의 새 배열 dict
    """
    T = len(arrays["valid"])
    n_new = int(np.floor((T - 1) * target_fps / fps + 1e-6)) + 1      # 마지막 원래 프레임의 시각을 넘지 않는 새 프레임 수
    pos = np.arange(n_new) * fps / target_fps                          # 새 프레임마다 원래 프레임 번호 (소수)
    i0 = np.minimum(np.floor(pos + 1e-6).astype(int), T - 1)
    w = pos - i0
    w[np.abs(w) < 1e-6] = 0.0
    i1 = np.minimum(i0 + 1, T - 1)
    exact = w == 0.0
    nearest = np.where(w < 0.5, i0, i1)

    valid = arrays["valid"][i0] & (arrays["valid"][i1] | exact[:, None])
    out = {}
    wb = w[:, None, None, None]
    for key in ("image", "world"):
        a = arrays[key]
        mixed = a[i0] * (1 - wb) + a[i1] * wb
        out[key] = np.where(exact[:, None, None, None], a[i0], mixed)
        out[key][~valid] = np.nan
    detected = arrays["detected"][nearest] & valid
    out.update(
        valid=valid,
        detected=detected,
        filled=valid & ~detected,
        handedness_score=np.where(detected, arrays["handedness_score"][nearest], 0.0),
        detected_raw=arrays["detected_raw"][nearest],
        slot_fixed=arrays["slot_fixed"][nearest],
    )
    return out


def process_file(in_path, out_path, cutoff_hz, max_gap=MAX_GAP, slot_fix=True):
    with np.load(in_path) as d:
        data = {k: d[k] for k in d.files}
    fps = float(data["fps"])
    image = data["image"].astype(np.float64)
    world = data["world"].astype(np.float64)
    detected_raw = data["detected"].astype(bool)
    score = data.get("handedness_score", detected_raw.astype(np.float32)).astype(np.float64)

    # 0) 손 칸 바로잡기
    if slot_fix:
        image, world, detected, score, slot_fixed, fix_info = fix_hand_slots(image, world, detected_raw, score)
    else:
        detected, slot_fixed, fix_info = detected_raw.copy(), np.zeros(len(detected_raw), dtype=bool), {}
    valid = detected.copy()
    filled = np.zeros_like(detected)

    for slot in range(len(HAND_SLOTS)):
        # 1) 짧은 끊김 이어 붙이기  2) 긴 끊김은 NaN으로 남음
        image[:, slot], filled[:, slot] = fill_short_gaps(image[:, slot], detected[:, slot], max_gap)
        world[:, slot], _ = fill_short_gaps(world[:, slot], detected[:, slot], max_gap)
        valid[:, slot] = detected[:, slot] | filled[:, slot]

    # 주된 움직임 주파수는 떨림 제거 전에 잰다 (기준 주파수를 정하는 근거이므로 필터의 영향을 받으면 안 됨)
    dom_hz = dominant_frequency(image, valid, fps)

    for slot in range(len(HAND_SLOTS)):
        # 3) 떨림 제거
        image[:, slot] = lowpass_segments(image[:, slot], valid[:, slot], cutoff_hz, fps)
        world[:, slot] = lowpass_segments(world[:, slot], valid[:, slot], cutoff_hz, fps)

    # 4) 30fps로 맞추기 (원래 fps에서 위 단계를 모두 마친 뒤)
    fps_original, frames_original = fps, len(detected)
    resampled = abs(fps - FPS) > FPS_TOLERANCE
    if resampled:
        new = resample_to_fps({"image": image, "world": world, "valid": valid, "detected": detected,
                               "filled": filled, "handedness_score": score, "detected_raw": detected_raw,
                               "slot_fixed": slot_fixed}, fps, FPS)
        image, world, valid, detected, filled = (new[k] for k in ("image", "world", "valid", "detected", "filled"))
        score, detected_raw, slot_fixed = new["handedness_score"], new["detected_raw"], new["slot_fixed"]
        fps = float(FPS)

    data.update(
        image=image.astype(np.float32),
        world=world.astype(np.float32),
        detected=detected,
        handedness_score=score.astype(np.float32),
        detected_raw=detected_raw,
        slot_fixed=slot_fixed,
        valid=valid,
        filled=filled,
        max_gap=np.int32(max_gap),
        cutoff_hz=np.float32(cutoff_hz),
        slot_fix=np.bool_(slot_fix),
        fps=np.float32(fps),
        fps_original=np.float32(fps_original),
        frames_original=np.int32(frames_original),
        resampled=np.bool_(resampled),
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, **data)

    row = {"label": in_path.parent.name, "video": in_path.stem, "frames": len(detected),
           "fps_original": round(fps_original, 2), "resampled_to_fps": FPS if resampled else ""}
    for slot, hand in enumerate(HAND_SLOTS):
        row[f"{hand}_detected_%"] = round(detected[:, slot].mean() * 100, 1)
        row[f"{hand}_valid_%"] = round(valid[:, slot].mean() * 100, 1)
    row["slot_fixed_frames"] = int(slot_fixed.sum())
    for key in ("dup_frames", "moved_hands", "slot_clashes", "hand_tracks"):
        row[key] = fix_info.get(key, "")
    row["filled_frames"] = int(filled.sum())
    row["remaining_gaps"] = sum(len(find_runs(~valid[:, s])) for s in range(len(HAND_SLOTS)))
    row["dominant_hz"] = "" if dom_hz is None else round(dom_hz, 2)
    return row


def process_split(split, cutoff_hz, max_gap=MAX_GAP, tag=None, slot_fix=True):
    keypoint_dir = SPLIT_DIRS[split]["keypoint"]
    processed_dir = with_tag(SPLIT_DIRS[split]["processed"], tag)
    paths = sorted(keypoint_dir.glob("*/*.npz"))
    print(f"\n[{split}] {rel(keypoint_dir)}/<클래스>/ 에서 키포인트 {len(paths)}개 발견")
    if not paths:
        return

    rows = []
    for i, path in enumerate(paths, 1):
        out = processed_dir / path.parent.name / path.name
        row = process_file(path, out, cutoff_hz, max_gap, slot_fix)
        rows.append(row)
        fix_note = (f"두 번 잡힌 손 {row['dup_frames']}프레임, 칸 옮김 {row['moved_hands']}, " if slot_fix else "")
        fps_note = (f", {row['fps_original']:g}fps -> {row['resampled_to_fps']}fps로 맞춤 ({row['frames']}프레임)"
                    if row["resampled_to_fps"] else "")
        print(f"  [{i}/{len(paths)}] {row['label']}/{row['video']}: {fix_note}"
              f"이어 붙인 프레임 {row['filled_frames']}, 남은 끊김 {row['remaining_gaps']}곳, "
              f"주된 움직임 {row['dominant_hz'] or '-'}Hz{fps_note}")

    summary = processed_dir / "postprocess_summary.csv"
    with open(summary, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"  후처리 요약 -> {rel(summary)}")


def main():
    parser = argparse.ArgumentParser(description="손 키포인트 후처리 (손 칸 바로잡기, 짧은 끊김 이어 붙이기, 떨림 제거)")
    parser.add_argument("--split", choices=["train", "test", "all"], default="all")
    parser.add_argument("--cutoff", type=float, default=CUTOFF_HZ,
                        help=f"떨림 제거 기준 주파수 Hz (기본 {CUTOFF_HZ}, 0이면 떨림 제거 안 함)")
    parser.add_argument("--max-gap", type=int, default=MAX_GAP,
                        help=f"이어 붙이는 최대 끊김 길이(프레임) (기본 {MAX_GAP}, 0이면 채우지 않음)")
    parser.add_argument("--no-slot-fix", action="store_true",
                        help="손 칸 바로잡기(두 번 잡힌 손 지우기, 손 줄기 다수결)를 하지 않는다")
    parser.add_argument("--tag", help="비교 실험용: data/processed_<tag>/ 에 따로 저장한다")
    args = parser.parse_args()

    print(f"설정: 손 칸 바로잡기 {'안 함' if args.no_slot_fix else '함'}, "
          f"이어 붙이는 최대 끊김 {args.max_gap}프레임, 떨림 제거 기준 {args.cutoff}Hz"
          + (f", 저장 폴더 이름 끝에 _{args.tag}" if args.tag else ""))
    splits = ["train", "test"] if args.split == "all" else [args.split]
    for split in splits:
        process_split(split, args.cutoff, args.max_gap, args.tag, slot_fix=not args.no_slot_fix)
    next_cmd = "python scripts/p2_create_dataset.py" + (f" --src {args.tag}" if args.tag else "")
    print(f"\n완료. 다음 단계: {next_cmd}")


if __name__ == "__main__":
    main()
