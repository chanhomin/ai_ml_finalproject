"""
config.py
기말 프로젝트(주방 조리 동작 인식)에서 여러 스크립트가 같이 쓰는 설정값.
값을 바꿀 때는 이 파일만 고치면 p1~p5에 똑같이 적용된다.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"

# ---- 클래스 ----
# 폴더 이름이 곧 클래스 이름이다.
# 영어로 두는 이유: OpenCV는 영상 위에 한글을 쓰지 못하고, 그래프에서도 한글이 깨지기 쉽다.
CLASSES = ["slice", "stir", "flip", "pour"]
CLASS_NAMES_KO = {"slice": "썰기", "stir": "젓기", "flip": "뒤집기", "pour": "붓기"}

# ---- 폴더 ----
# 영상 → 키포인트(p1) → 후처리(p1_2) 순서로 같은 하위 폴더 구조가 이어진다.
#   예: raw_videos/slice/slice_A_top_01.mp4
#       → raw_keypoints/slice/slice_A_top_01.npz
#       → processed/slice/slice_A_top_01.npz
# test는 학습에 쓰지 않은 세션(다른 주방, 다른 날)의 영상이다. 학습·검증에는 절대 쓰지 않는다.
SPLIT_DIRS = {
    "train": {
        "video": DATA_DIR / "raw_videos",
        "keypoint": DATA_DIR / "raw_keypoints",
        "processed": DATA_DIR / "processed",
    },
    "test": {
        "video": DATA_DIR / "test_videos",
        "keypoint": DATA_DIR / "test_keypoints",
        "processed": DATA_DIR / "processed_test",
    },
}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv"}

# ---- 영상과 구간 ----
FPS = 30            # 모델이 쓰는 fps. 다른 fps 영상은 p1_2가 시간축을 30fps로 맞춘다 (p1은 안내만 한다)
SEQ_LENGTH = 30     # 모델 입력 한 구간 = 30프레임 = 1초
STRIDE = 15         # 구간을 15프레임(0.5초)씩 밀면서 자른다

# ---- 영상에서 남길 부분 (p2) ----
# 녹화 버튼을 누르고 끄는 손동작, 동작 사이에 멈춘 시간은 라벨과 다른 동작이라 데이터셋에서 뺀다.
# trim.csv 한 줄 = 남길 부분 하나 (video, start_sec, end_sec). 한 영상에 여러 줄을 쓸 수 있다.
# trim.csv에 없는 영상은 앞뒤를 EDGE_TRIM_SEC초씩 잘라 낸다.
TRIM_CSV = DATA_DIR / "trim.csv"
EDGE_TRIM_SEC = 2.0

# ---- 손 ----
NUM_LANDMARKS = 21              # MediaPipe Hands의 한 손 관절 수
HAND_SLOTS = ["right", "left"]  # 배열의 0번 칸 = 오른손, 1번 칸 = 왼손

# ---- 데이터셋과 결과 ----
DATASET_DIR = DATA_DIR / "dataset"            # p2 출력: dataset/<이름>/
RESULTS_DIR = ROOT / "results"
RUNS_DIR = RESULTS_DIR / "runs"               # p3·p4 출력: runs/<실행 이름>/
EXPERIMENTS_CSV = RESULTS_DIR / "experiments.csv"

# ---- 실험 ----
VAL_RATIO = 0.2        # 클래스마다 영상의 20%를 검증으로
SPLIT_SEED = 42        # 학습·검증 영상을 나누는 시드. 모든 실험이 같은 분할을 쓰게 고정한다
SEEDS = [42, 43, 44]   # 같은 설정을 시드 3개로 학습해 평균 ± 표준편차를 낸다


def with_tag(path, tag=None):
    """비교 실험용 폴더 이름: processed -> processed_<tag>"""
    return path if not tag else path.with_name(f"{path.name}_{tag}")
