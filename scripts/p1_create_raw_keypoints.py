"""
p1_create_raw_keypoints.py
영상에서 MediaPipe Hands로 두 손의 키포인트를 뽑아 .npz로 저장한다.
(실행 순서: p1 -> p1_2 -> p2 -> p3 -> p4)

입력:  data/raw_videos/<클래스>/*.mp4    학습·검증용 (세션 A, B)
       data/test_videos/<클래스>/*.mp4   테스트용 (세션 C)
       하위 폴더 이름이 라벨이 된다. 폴더 바로 아래에 있는 영상은 읽지 않는다.
출력:  data/raw_keypoints/<클래스>/<영상 이름>.npz
       data/test_keypoints/<클래스>/<영상 이름>.npz
       각 키포인트 폴더의 detection_summary.csv  (영상별 손 검출률, 보고서 데이터셋 표용)

실행:  python scripts/p1_create_raw_keypoints.py                 학습·테스트 영상 모두 (이미 뽑은 영상은 건너뜀)
       python scripts/p1_create_raw_keypoints.py --split test     테스트 영상만
       python scripts/p1_create_raw_keypoints.py --overwrite      이미 뽑은 영상도 다시
       python scripts/p1_create_raw_keypoints.py --youtube <URL> --label slice
                                                                  유튜브 영상을 학습 영상 폴더에 받기만 함

.npz 안의 배열  (T = 프레임 수, 2 = 오른손/왼손, 21 = 관절, 3 = x,y,z)
  image             (T,2,21,3)  화면 기준 좌표. x,y는 화면 너비·높이로 나눈 0~1 값, z는 손목 기준 깊이.
                                손이 화면에서 어디로 움직였는지(젓기의 원 등)는 이 좌표에만 남는다.
  world             (T,2,21,3)  손 중심을 원점으로 한 3D 좌표(미터). 손 모양은 담지만 손 전체의 이동은 담지 않는다.
  detected          (T,2)       그 프레임에서 손이 검출됐는지. 검출되지 않은 칸의 좌표는 NaN.
  handedness_score  (T,2)       MediaPipe가 오른손/왼손을 판단한 확신도
  handedness_conflicts          두 손이 모두 같은 쪽 손으로 판단된 프레임 수
  pad, min_detection_confidence 추출할 때 쓴 여백 비율(가로, 세로)과 검출 기준 (아래 PAD_X, PAD_Y 설명)
  fps, width, height, label, source, hand_slots
"""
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

# MediaPipe는 셀카처럼 좌우가 뒤집힌 영상을 가정하고 오른손/왼손을 판단한다.
# 후면 카메라 영상은 뒤집혀 있지 않으므로 판단 결과를 반대로 읽어야 한다.
# 전면 카메라로 좌우가 뒤집힌 영상을 찍었다면 True로 바꾼다.
VIDEO_IS_MIRRORED = False

HANDS_OPTIONS = dict(
    static_image_mode=False,       # 영상이므로 앞 프레임에서 찾은 손을 이어서 추적한다
    max_num_hands=2,
    model_complexity=1,
    min_detection_confidence=0.3,  # 기본값 0.5에서 낮춤 (아래 PAD 설명 참고)
    min_tracking_confidence=0.3,
)

# 프레임 둘레에 붙이는 검은 여백 (영상 너비·높이에 대한 비율, 한쪽마다)
# 탑 뷰에서 칼 든 손은 화면 오른쪽 아래 끝에 걸쳐 손목이 잘린다. 이렇게 가장자리에 붙은 손을 MediaPipe가 잘 놓쳤다.
# 여백을 붙여 손이 가장자리에서 떨어지게 하고 기준을 0.3으로 낮추니 칼 든 손 검출률이 올랐다 (2026-12-19 시험):
#   slice_A_top_02  5% -> 100%,  slice_B_top_02  31% -> 74%   (그림으로 진짜 손인지 확인함)
# 손이 거의 화면 밖에 있는 영상(slice_A_top_04 등)은 그대로였다. 이런 손은 다시 찍어야 한다.
# 좌표는 여백을 뺀 원래 화면 기준으로 되돌려 저장하므로, 손이 화면 밖으로 조금 나가면 0~1을 벗어날 수 있다.
PAD_X = 0.10    # 왼쪽·오른쪽에 너비의 10%씩
PAD_Y = 1 / 6   # 위·아래에 높이의 1/6씩


def rel(path):
    """출력용: 프로젝트 폴더 기준 상대 경로"""
    try:
        return Path(path).resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


def label_to_slot(mediapipe_label):
    """MediaPipe의 'Left'/'Right' 판단을 실제 손의 칸 번호(0 = 오른손, 1 = 왼손)로 바꾼다."""
    is_right = mediapipe_label == "Right"
    if not VIDEO_IS_MIRRORED:
        is_right = not is_right
    return HAND_SLOTS.index("right" if is_right else "left")


def extract_hand_keypoints(video_path):
    """영상 한 개 → 프레임마다 두 손의 키포인트. 손이 검출되지 않은 프레임도 빠뜨리지 않고 NaN으로 남긴다."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise IOError("영상을 열 수 없습니다")
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    n_slots = len(HAND_SLOTS)
    image, world, detected, score = [], [], [], []
    conflicts = 0

    # 여백을 붙인 화면의 좌표 -> 원래 화면의 좌표: x = (x' * 여백 포함 너비 - 왼쪽 여백) / 원래 너비 (y도 같은 방식)
    # z는 MediaPipe가 x와 같은 크기(화면 너비)로 맞춘 값이라 너비 비율만 곱한다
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
                # 오른손/왼손 판단 확신도가 높은 손부터 칸을 정한다
                found = sorted(found, key=lambda h: h[2].classification[0].score, reverse=True)
                for landmarks, world_landmarks, handedness in found:
                    side = handedness.classification[0]
                    slot = label_to_slot(side.label)
                    if detected_f[slot]:
                        # 두 손이 모두 같은 쪽으로 판단됨: 한 사람의 손은 둘뿐이므로 확신도가 낮은 손을 남은 칸에 넣는다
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
    """video_dir/<하위 폴더>/ 안의 영상 파일 목록"""
    if not video_dir.exists():
        return []
    videos = []
    for sub in sorted(p for p in video_dir.iterdir() if p.is_dir()):
        videos += sorted(f for f in sub.iterdir() if f.suffix.lower() in VIDEO_EXTENSIONS)
    return videos


def write_summary(keypoint_dir):
    """키포인트 폴더의 모든 .npz에서 영상별 손 검출률을 모아 detection_summary.csv로 저장한다."""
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
    # utf-8-sig: 엑셀에서 열어도 한글이 깨지지 않게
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
    """유튜브 영상을 학습 영상 폴더(raw_videos/<label>/)에 받고, 출처를 youtube_sources.csv에 남긴다.
    최종 안내: 학습 데이터는 공개 영상도 되지만 출처를 적어야 하고, 테스트 영상은 직접 찍는다."""
    from yt_dlp import YoutubeDL   # 유튜브를 쓸 때만 필요하므로 여기서 불러온다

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
