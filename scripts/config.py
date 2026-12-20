from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"

CLASSES = ["slice", "stir", "flip", "pour"]
CLASS_NAMES_KO = {"slice": "썰기", "stir": "젓기", "flip": "뒤집기", "pour": "붓기"}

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

FPS = 30
SEQ_LENGTH = 30
STRIDE = 15

TRIM_CSV = DATA_DIR / "trim.csv"
EDGE_TRIM_SEC = 2.0

NUM_LANDMARKS = 21
HAND_SLOTS = ["right", "left"]

DATASET_DIR = DATA_DIR / "dataset"
RESULTS_DIR = ROOT / "results"
RUNS_DIR = RESULTS_DIR / "runs"
EXPERIMENTS_CSV = RESULTS_DIR / "experiments.csv"

VAL_RATIO = 0.2
SPLIT_SEED = 42
SEEDS = [42, 43, 44]


def with_tag(path, tag=None):
    return path if not tag else path.with_name(f"{path.name}_{tag}")
