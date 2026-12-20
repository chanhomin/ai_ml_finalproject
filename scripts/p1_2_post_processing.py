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

MAX_GAP = 5
CUTOFF_HZ = 8.0
FILTER_ORDER = 2

DUP_DIST = 0.05
LINK_DIST = 0.12
LINK_GAP = 5

FPS_TOLERANCE = 1.0


def rel(path):
    try:
        return Path(path).resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


def find_runs(mask):
    padded = np.concatenate([[False], mask, [False]]).astype(np.int8)
    diff = np.diff(padded)
    return list(zip(np.where(diff == 1)[0], np.where(diff == -1)[0]))


def fix_hand_slots(image, world, detected, score):
    T, n_slots = detected.shape
    dup = np.zeros(T, dtype=bool)
    frames = []
    for t in range(T):
        slots = [s for s in range(n_slots) if detected[t, s]]
        if len(slots) == 2:
            dist = np.nanmean(np.linalg.norm(image[t, 0, :, :2] - image[t, 1, :, :2], axis=-1))
            if dist < DUP_DIST:
                slots = [int(np.argmax(score[t]))]
                dup[t] = True
        frames.append([(s, image[t, s, 0, :2], 0.0 if dup[t] else float(score[t, s])) for s in slots])

    tracks, active = [], []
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

    placed = {}
    for k, tr in enumerate(tracks):
        votes = tr["votes"]
        tr["margin"] = abs(votes[0] - votes[1]) / votes.sum() if votes.sum() > 0 else 0.0
        for t, s in tr["members"]:
            new = int(np.argmax(votes)) if votes.sum() > 0 else s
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
    if cutoff_hz <= 0:
        return coords
    if cutoff_hz >= fps / 2:
        raise ValueError(f"기준 주파수 {cutoff_hz}Hz는 fps의 절반({fps / 2:.1f}Hz)보다 작아야 합니다")
    b, a = butter(order, cutoff_hz / (fps / 2))
    padlen = 3 * max(len(a), len(b))
    out = coords.copy()
    for start, end in find_runs(valid):
        if end - start > padlen:
            out[start:end] = filtfilt(b, a, coords[start:end], axis=0)
    return out


def dominant_frequency(image, valid, fps, min_seconds=2.0):
    best_freq, best_power = None, 0.0
    for slot in range(image.shape[1]):
        runs = find_runs(valid[:, slot])
        if not runs:
            continue
        start, end = max(runs, key=lambda r: r[1] - r[0])
        if end - start < min_seconds * fps:
            continue
        wrist = detrend(image[start:end, slot, 0, :2], axis=0)
        power = (np.abs(np.fft.rfft(wrist, axis=0)) ** 2).sum(axis=1)
        freqs = np.fft.rfftfreq(end - start, d=1 / fps)
        band = freqs >= 0.5
        peak = int(np.argmax(power[band]))
        if power[band][peak] > best_power:
            best_freq, best_power = float(freqs[band][peak]), float(power[band][peak])
    return best_freq


def resample_to_fps(arrays, fps, target_fps):
    T = len(arrays["valid"])
    n_new = int(np.floor((T - 1) * target_fps / fps + 1e-6)) + 1
    pos = np.arange(n_new) * fps / target_fps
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

    if slot_fix:
        image, world, detected, score, slot_fixed, fix_info = fix_hand_slots(image, world, detected_raw, score)
    else:
        detected, slot_fixed, fix_info = detected_raw.copy(), np.zeros(len(detected_raw), dtype=bool), {}
    valid = detected.copy()
    filled = np.zeros_like(detected)

    for slot in range(len(HAND_SLOTS)):
        image[:, slot], filled[:, slot] = fill_short_gaps(image[:, slot], detected[:, slot], max_gap)
        world[:, slot], _ = fill_short_gaps(world[:, slot], detected[:, slot], max_gap)
        valid[:, slot] = detected[:, slot] | filled[:, slot]

    dom_hz = dominant_frequency(image, valid, fps)

    for slot in range(len(HAND_SLOTS)):
        image[:, slot] = lowpass_segments(image[:, slot], valid[:, slot], cutoff_hz, fps)
        world[:, slot] = lowpass_segments(world[:, slot], valid[:, slot], cutoff_hz, fps)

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
