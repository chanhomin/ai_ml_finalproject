import argparse
import csv
import sys
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
from config import CLASSES, FPS, HAND_SLOTS, NUM_LANDMARKS, ROOT, SPLIT_DIRS, VIDEO_EXTENSIONS

VIDEO_IS_MIRRORED = False

HANDS_OPTIONS = dict(
    static_image_mode=False,
    max_num_hands=2,
    model_complexity=1,
    min_detection_confidence=0.3,
    min_tracking_confidence=0.3,
)

PAD_X = 0.10
PAD_Y = 1 / 6


def rel(path):
    try:
        return Path(path).resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


def label_to_slot(mediapipe_label):
    is_right = mediapipe_label == "Right"
    if not VIDEO_IS_MIRRORED:
        is_right = not is_right
    return HAND_SLOTS.index("right" if is_right else "left")


def extract_hand_keypoints(video_path):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise IOError("영상을 열 수 없습니다")
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    n_slots = len(HAND_SLOTS)
    image, world, detected, score = [], [], [], []
    conflicts = 0

    pad_left, pad_top = int(round(width * PAD_X)), int(round(height * PAD_Y))
    padded_w, padded_h = width + 2 * pad_left, height + 2 * pad_top
    scale = np.array([padded_w / width, padded_h / height, padded_w / width], dtype=np.float32)
    shift = np.array([pad_left / width, pad_top / height, 0.0], dtype=np.float32)

    with mp.solutions.hands.Hands(**HANDS_OPTIONS) as hands:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.copyMakeBorder(frame, pad_top, pad_top, pad_left, pad_left,
                                       cv2.BORDER_CONSTANT, value=(0, 0, 0))
            result = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

            image_f = np.full((n_slots, NUM_LANDMARKS, 3), np.nan, dtype=np.float32)
            world_f = np.full((n_slots, NUM_LANDMARKS, 3), np.nan, dtype=np.float32)
            detected_f = np.zeros(n_slots, dtype=bool)
            score_f = np.zeros(n_slots, dtype=np.float32)

            if result.multi_hand_landmarks:
                found = zip(result.multi_hand_landmarks,
                            result.multi_hand_world_landmarks,
                            result.multi_handedness)
                found = sorted(found, key=lambda h: h[2].classification[0].score, reverse=True)
                for landmarks, world_landmarks, handedness in found:
                    side = handedness.classification[0]
                    slot = label_to_slot(side.label)
                    if detected_f[slot]:
                        slot = 1 - slot
                        conflicts += 1
                        if detected_f[slot]:
                            continue
                    image_f[slot] = np.array([[p.x, p.y, p.z] for p in landmarks.landmark]) * scale - shift
                    world_f[slot] = [[p.x, p.y, p.z] for p in world_landmarks.landmark]
                    detected_f[slot] = True
                    score_f[slot] = side.score

            image.append(image_f)
            world.append(world_f)
            detected.append(detected_f)
            score.append(score_f)
    cap.release()

    if not image:
        raise ValueError("프레임을 하나도 읽지 못했습니다")

    return {
        "image": np.stack(image),
        "world": np.stack(world),
        "detected": np.stack(detected),
        "handedness_score": np.stack(score),
        "handedness_conflicts": np.int32(conflicts),
        "fps": np.float32(fps),
        "width": np.int32(width),
        "height": np.int32(height),
        "pad": np.array([PAD_X, PAD_Y], dtype=np.float32),
        "min_detection_confidence": np.float32(HANDS_OPTIONS["min_detection_confidence"]),
    }


def find_videos(video_dir):
    if not video_dir.exists():
        return []
    videos = []
    for sub in sorted(p for p in video_dir.iterdir() if p.is_dir()):
        videos += sorted(f for f in sub.iterdir() if f.suffix.lower() in VIDEO_EXTENSIONS)
    return videos


def write_summary(keypoint_dir):
    rows = []
    for path in sorted(keypoint_dir.glob("*/*.npz")):
        with np.load(path) as d:
            detected = d["detected"]
            fps = float(d["fps"])
            conflicts = int(d["handedness_conflicts"])
        rows.append({
            "label": path.parent.name,
            "video": path.stem,
            "frames": len(detected),
            "seconds": round(len(detected) / fps, 1) if fps > 0 else "",
            "fps": round(fps, 2),
            "right_%": round(detected[:, 0].mean() * 100, 1),
            "left_%": round(detected[:, 1].mean() * 100, 1),
            "both_%": round(detected.all(axis=1).mean() * 100, 1),
            "none_%": round((~detected.any(axis=1)).mean() * 100, 1),
            "handedness_conflicts": conflicts,
        })
    if not rows:
        return
    out = keypoint_dir / "detection_summary.csv"
    with open(out, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"  검출률 요약 -> {rel(out)}")


def process_split(split, overwrite=False):
    video_dir = SPLIT_DIRS[split]["video"]
    keypoint_dir = SPLIT_DIRS[split]["keypoint"]
    videos = find_videos(video_dir)
    print(f"\n[{split}] {rel(video_dir)}/<클래스>/ 에서 영상 {len(videos)}개 발견")

    warned = set()
    for i, video in enumerate(videos, 1):
        label = video.parent.name
        name = f"{label}/{video.name}"
        head = f"  [{i}/{len(videos)}] {name}:"
        out = keypoint_dir / label / f"{video.stem}.npz"

        if label not in CLASSES and label not in warned:
            print(f"  [경고] '{label}' 폴더는 클래스 목록 {CLASSES}에 없습니다. "
                  "(여러 동작을 이어 찍은 데모 영상 폴더라면 괜찮습니다)")
            warned.add(label)
        if out.exists() and not overwrite:
            print(f"{head} 이미 있어서 건너뜀")
            continue

        try:
            data = extract_hand_keypoints(video)
        except (IOError, ValueError) as e:
            print(f"{head} 실패 - {e}")
            continue

        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out, **data,
            label=np.array(label),
            source=np.array(rel(video)),
            hand_slots=np.array(HAND_SLOTS),
        )

        fps = float(data["fps"])
        rates = data["detected"].mean(axis=0) * 100
        fps_note = "" if abs(fps - FPS) <= 1 else f"  [안내] {fps:.1f}fps 영상입니다 (p1_2에서 {FPS}fps로 맞춥니다)"
        print(f"{head} {len(data['detected'])}프레임, 오른손 {rates[0]:.0f}%, 왼손 {rates[1]:.0f}% 검출{fps_note}")

    write_summary(keypoint_dir)


def download_youtube(url, label):
    from yt_dlp import YoutubeDL

    out_dir = SPLIT_DIRS["train"]["video"] / label
    out_dir.mkdir(parents=True, exist_ok=True)
    with YoutubeDL({"quiet": True}) as ydl:
        info = ydl.extract_info(url, download=False)

    path = out_dir / f"{label}_yt_{info['id']}.mp4"
    options = {
        "format": "bv*[ext=mp4][vcodec^=avc1][height<=1080]/b[ext=mp4]/b",
        "outtmpl": str(path),
        "quiet": True,
    }
    with YoutubeDL(options) as ydl:
        ydl.download([url])

    sources = out_dir.parent / "youtube_sources.csv"
    is_new = not sources.exists()
    with open(sources, "a", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        if is_new:
            writer.writerow(["label", "file", "url", "title", "uploader"])
        writer.writerow([label, path.name, url, info.get("title", ""), info.get("uploader", "")])
    print(f"받음 -> {rel(path)}")


def main():
    parser = argparse.ArgumentParser(description="영상에서 두 손의 키포인트를 뽑는다.")
    parser.add_argument("--split", choices=["train", "test", "all"], default="all")
    parser.add_argument("--overwrite", action="store_true", help="이미 뽑은 영상도 다시 뽑는다")
    parser.add_argument("--youtube", nargs="+", metavar="URL", help="유튜브 영상을 학습 영상 폴더에 받기만 한다")
    parser.add_argument("--label", choices=CLASSES, help="--youtube로 받을 영상의 클래스")
    args = parser.parse_args()

    if args.youtube:
        if not args.label:
            parser.error("--youtube를 쓸 때는 --label도 정해야 합니다")
        for url in args.youtube:
            download_youtube(url, args.label)
        print("\n다운로드 완료. 키포인트는 python scripts/p1_create_raw_keypoints.py 로 뽑으세요.")
        return

    splits = ["train", "test"] if args.split == "all" else [args.split]
    for split in splits:
        process_split(split, overwrite=args.overwrite)
    print("\n완료. 다음 단계: python scripts/p1_2_post_processing.py")


if __name__ == "__main__":
    main()
