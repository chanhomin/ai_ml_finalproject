import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
import analysis as A
import p2_create_dataset as P2
import p3_train_mlp as P3
import p4_evaluate_test as P4
from config import (CLASS_NAMES_KO, DATASET_DIR, HAND_SLOTS, RESULTS_DIR, RUNS_DIR, SPLIT_DIRS, TRIM_CSV,
                    VIDEO_EXTENSIONS)

DEMO_DIR = RESULTS_DIR / "demo"

OUT_W, OUT_H = 1920, 1080
VIDEO_W, VIDEO_H = 1440, 810
PANEL_W = OUT_W - VIDEO_W
STRIP_H = OUT_H - VIDEO_H
TRACK_L, TRACK_R = 230, OUT_W - 40
INTRO_SEC = 4.0
HOLD_SEC = 2.5

BG, BG_STRIP, TRACK_EMPTY = (28, 30, 36), (20, 22, 27), (62, 65, 74)
WHITE, MUTED = (240, 241, 244), (160, 165, 175)
CLASS_COLORS = {"slice": (66, 120, 230), "stir": (230, 140, 20), "flip": (160, 90, 220), "pour": (30, 175, 195)}
STATE_STYLE = {
    "correct": ((40, 165, 85), "맞음"),
    "wrong": ((225, 60, 60), "틀림"),
    "unlabeled": ((115, 120, 130), "라벨 없음 (편집으로 뺀 부분)"),
    "no_hands": ((115, 120, 130), "손이 거의 안 보여 예측 안 함"),
    "warmup": ((115, 120, 130), "1초 모으는 중"),
}
HAND_COLORS = {"right": (255, 212, 0), "left": (110, 200, 255)}
HAND_NAMES_KO = {"right": "오른손", "left": "왼손"}

CONNECTIONS = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12),
               (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)]

FONT_CANDIDATES = {
    False: ["C:/Windows/Fonts/malgun.ttf", "/System/Library/Fonts/AppleSDGothicNeo.ttc",
            "/usr/share/fonts/truetype/nanum/NanumGothic.ttf"],
    True: ["C:/Windows/Fonts/malgunbd.ttf", "/System/Library/Fonts/AppleSDGothicNeo.ttc",
           "/usr/share/fonts/truetype/nanum/NanumGothicBold.ttf"],
}
_FONT_CACHE = {}


def font(size, bold=False):
    key = (size, bold)
    if key not in _FONT_CACHE:
        path = next((p for p in FONT_CANDIDATES[bold] if Path(p).exists()), None)
        if path is None:
            print("  [경고] 한글 글꼴을 찾지 못했습니다. 글자가 깨질 수 있습니다 (FONT_CANDIDATES에 글꼴 경로를 넣으세요)")
            _FONT_CACHE[key] = ImageFont.load_default()
        else:
            _FONT_CACHE[key] = ImageFont.truetype(path, size)
    return _FONT_CACHE[key]


def ko_en(cls):
    return f"{CLASS_NAMES_KO.get(cls, cls)} {cls}"


def to_bgr(img):
    return cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)


def find_test_videos(names=None, need_video=True):
    proc_dir, video_dir = SPLIT_DIRS["test"]["processed"], SPLIT_DIRS["test"]["video"]
    items = []
    for cls in CLASS_NAMES_KO:
        for npz in sorted((proc_dir / cls).glob("*.npz")):
            if names and npz.stem not in names:
                continue
            videos = [p for p in (video_dir / cls).glob(npz.stem + ".*") if p.suffix.lower() in VIDEO_EXTENSIONS]
            if not videos and need_video:
                print(f"  [경고] {cls}/{npz.stem}: 원본 영상이 {P3.rel(video_dir / cls)}에 없어서 건너뜁니다 "
                      f"(영상 없이 표만 만들려면 --no-video)")
                continue
            items.append({"label": cls, "name": npz.stem, "npz": npz, "video": videos[0] if videos else None})
    return items


def predict_video(item, models, ckpt, cfg, trims):
    with np.load(item["npz"]) as d:
        data = {k: d[k] for k in d.files}
    classes, features, L = ckpt["classes"], cfg["features"], cfg["seq_length"]
    fps = float(data["fps"])
    coords = P2.frame_coords(data, features)
    valid = data["valid"].astype(bool)
    n = len(coords)

    def probs_of(xs, ms):
        if not xs:
            return np.zeros((0, len(classes)), np.float32)
        X = P3.norm_apply(np.stack(xs), np.stack(ms), ckpt["norm_mean"], ckpt["norm_std"])
        return np.mean([P3.predict(m, X, len(classes), "cpu") for _, m, _ in models], axis=0)

    xs, ms, infos, _ = P2.make_windows(coords, valid, fps, L, 1, cfg["max_missing"], features)
    frame_probs = np.full((n, len(classes)), np.nan, np.float32)
    for info, p in zip(infos, probs_of(xs, ms)):
        frame_probs[info["start_frame"] + L - 1] = p

    trim_args = SimpleNamespace(no_trim=cfg["trim"]["no_trim"], edge_trim=cfg["trim"]["edge_trim_sec"])
    ranges, _ = P2.keep_ranges(item["name"], n, fps, trims, trim_args)
    kept = np.zeros(n, bool)
    rows = []
    for s, e in ranges:
        kept[s:e] = True
        if e - s < L:
            continue
        xs2, ms2, inf2, _ = P2.make_windows(coords[s:e], valid[s:e], fps, L, cfg["stride"], cfg["max_missing"],
                                            features, offset=s)
        for info, p in zip(inf2, probs_of(xs2, ms2)):
            rows.append({"video": item["name"], "start_frame": info["start_frame"],
                         **{f"p_{c}": float(v) for c, v in zip(classes, p)}})

    y = classes.index(item["label"])
    has_pred = ~np.isnan(frame_probs).any(axis=1)
    pred = np.where(has_pred, np.nan_to_num(frame_probs).argmax(axis=1), -1)
    state = np.full(n, "warmup", dtype=object)
    state[L - 1:] = "no_hands"
    state[has_pred & ~kept] = "unlabeled"
    state[has_pred & kept & (pred == y)] = "correct"
    state[has_pred & kept & (pred != y)] = "wrong"
    item.update(fps=fps, n=n, data=data, valid=valid, probs=frame_probs, pred=pred, state=state, kept=kept,
                ranges=ranges, windows=pd.DataFrame(rows), classes=classes, L=L)
    return item


def video_judgement(item):
    w, classes = item["windows"], item["classes"]
    if len(w) == 0:
        return None
    mean = w[[f"p_{c}" for c in classes]].mean().to_numpy()
    k = int(mean.argmax())
    return {"video": item["name"], "label": item["label"], "windows": len(w),
            **{f"p_{c}": round(float(v), 4) for c, v in zip(classes, mean)},
            "pred": classes[k], "confidence": round(float(mean[k]), 4), "correct": classes[k] == item["label"]}


def compare_with_p4(windows, run_dir, classes):
    path = Path(run_dir) / "test" / "test_predictions.csv"
    if not path.exists() or len(windows) == 0:
        return None
    cols = [f"p_{c}" for c in classes]
    p4 = pd.read_csv(path, encoding="utf-8-sig").groupby(["video", "start_frame"])[cols].mean().reset_index()
    m = windows.merge(p4, on=["video", "start_frame"], suffixes=("", "_p4"), how="outer", indicator=True)
    if (m["_merge"] != "both").any():
        return {"missing": int((m["_merge"] != "both").sum()), "max_diff": np.nan}
    diff = np.abs(m[cols].to_numpy() - m[[c + "_p4" for c in cols]].to_numpy()).max()
    return {"missing": 0, "max_diff": float(diff), "windows": len(m)}


def frame_x(t, n):
    return TRACK_L + (TRACK_R - TRACK_L) * t / max(n, 1)


def build_strip(item):
    img = Image.new("RGB", (OUT_W, STRIP_H), BG_STRIP)
    d = ImageDraw.Draw(img)
    n, classes = item["n"], item["classes"]
    rows = {"pred": (24, 70), "state": (82, 128)}
    d.text((32, rows["pred"][0] + 10), "예측", font=font(24, True), fill=WHITE)
    d.text((32, rows["state"][0] + 10), "맞음 / 틀림", font=font(24, True), fill=WHITE)
    for px in range(TRACK_R - TRACK_L):
        t = min(int(px * n / (TRACK_R - TRACK_L)), n - 1)
        p = item["pred"][t]
        c_pred = CLASS_COLORS[classes[p]] if p >= 0 else TRACK_EMPTY
        c_state = STATE_STYLE[item["state"][t]][0] if item["state"][t] in ("correct", "wrong") else TRACK_EMPTY
        d.line([(TRACK_L + px, rows["pred"][0]), (TRACK_L + px, rows["pred"][1])], fill=c_pred)
        d.line([(TRACK_L + px, rows["state"][0]), (TRACK_L + px, rows["state"][1])], fill=c_state)
    dur = n / item["fps"]
    step = 5 if dur > 12 else 2
    for s in np.arange(0, dur + 1e-6, step):
        x = frame_x(s * item["fps"], n)
        d.line([(x, 132), (x, 140)], fill=MUTED, width=2)
        d.text((x - 10, 144), f"{s:g}s", font=font(18), fill=MUTED)
    x, y = 32, 200
    for c in classes:
        d.rectangle([x, y + 6, x + 26, y + 30], fill=CLASS_COLORS[c])
        d.text((x + 34, y + 3), ko_en(c), font=font(22), fill=WHITE)
        x += 34 + d.textlength(ko_en(c), font=font(22)) + 34
    x += 30
    for key, text in (("correct", "맞음"), ("wrong", "틀림")):
        d.rectangle([x, y + 6, x + 26, y + 30], fill=STATE_STYLE[key][0])
        d.text((x + 34, y + 3), text, font=font(22), fill=WHITE)
        x += 34 + d.textlength(text, font=font(22)) + 34
    d.rectangle([x, y + 6, x + 26, y + 30], fill=TRACK_EMPTY)
    d.text((x + 34, y + 3), "라벨 없음 · 예측 안 함", font=font(22), fill=WHITE)
    return img


def strip_with_marker(strip, t, n):
    img = strip.copy()
    d = ImageDraw.Draw(img)
    x = frame_x(t + 0.5, n)
    d.line([(x, 16), (x, 136)], fill=WHITE, width=3)
    d.polygon([(x - 8, 6), (x + 8, 6), (x, 16)], fill=WHITE)
    return img


def draw_panel(item, t, index, total):
    img = Image.new("RGB", (PANEL_W, VIDEO_H), BG)
    d = ImageDraw.Draw(img)
    x0, x1 = 32, PANEL_W - 32
    classes, state = item["classes"], item["state"][t]
    color, state_text = STATE_STYLE[state]
    d.text((x0, 22), f"테스트 영상 {index}/{total}   {t / item['fps']:5.1f}초", font=font(20), fill=MUTED)
    d.text((x0, 64), "정답", font=font(22), fill=MUTED)
    d.text((x0, 94), ko_en(item["label"]), font=font(40, True), fill=WHITE)

    d.text((x0, 172), "예측 (지난 1초)", font=font(22), fill=MUTED)
    d.rounded_rectangle([x0, 204, x1, 292], radius=14, fill=color)
    p = item["pred"][t]
    probs = item["probs"][t]
    d.text((x0 + 22, 222), ko_en(classes[p]) if p >= 0 else "-", font=font(42, True), fill=WHITE)
    if p >= 0:
        conf = f"{probs[p] * 100:.0f}%"
        d.text((x1 - 22 - d.textlength(conf, font=font(36, True)), 230), conf, font=font(36, True), fill=WHITE)
    d.text((x0, 306), state_text, font=font(26, True), fill=WHITE if state in ("correct", "wrong") else MUTED)

    d.text((x0, 376), "클래스별 확률", font=font(22), fill=MUTED)
    for k, c in enumerate(classes):
        y = 414 + k * 62
        val = 0.0 if p < 0 else float(probs[k])
        d.text((x0, y), ko_en(c), font=font(22, k == p), fill=WHITE)
        d.text((x1 - 64, y), f"{val * 100:3.0f}%" if p >= 0 else "  -", font=font(22, k == p), fill=WHITE)
        d.rounded_rectangle([x0, y + 32, x1, y + 46], radius=7, fill=TRACK_EMPTY)
        if val > 0.005:
            d.rounded_rectangle([x0, y + 32, x0 + max(14, (x1 - x0) * val), y + 46], radius=7, fill=CLASS_COLORS[c])

    L = item["L"]
    recent = item["valid"][max(0, t - L + 1):t + 1]
    d.text((x0, 676), "잡힌 손 (지금 · 지난 1초)", font=font(22), fill=MUTED)
    for k, hand in enumerate(HAND_SLOTS):
        y = 714 + k * 42
        on = bool(item["valid"][t, k])
        d.ellipse([x0, y + 4, x0 + 22, y + 26], fill=HAND_COLORS[hand] if on else None,
                  outline=HAND_COLORS[hand], width=3)
        d.text((x0 + 36, y), f"{HAND_NAMES_KO[hand]} 칸   {'잡힘' if on else '안 잡힘'}   {recent[:, k].mean() * 100:3.0f}%",
               font=font(24), fill=WHITE)
    return img


def draw_hands(frame, item, t):
    pts_all = item["data"]["image"][t]
    for k, hand in enumerate(HAND_SLOTS):
        if not item["valid"][t, k]:
            continue
        pts = np.stack([pts_all[k, :, 0] * VIDEO_W, pts_all[k, :, 1] * VIDEO_H], axis=1)
        if not np.isfinite(pts).all():
            continue
        pts = pts.round().astype(int)
        color = HAND_COLORS[hand][::-1]
        for a, b in CONNECTIONS:
            cv2.line(frame, tuple(pts[a]), tuple(pts[b]), color, 4, cv2.LINE_AA)
        for p in pts:
            cv2.circle(frame, tuple(p), 6, color, -1, cv2.LINE_AA)
            cv2.circle(frame, tuple(p), 6, (30, 30, 30), 1, cv2.LINE_AA)
    return frame


def draw_judgement(canvas_bgr, judge):
    img = Image.fromarray(cv2.cvtColor(canvas_bgr, cv2.COLOR_BGR2RGB))
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(overlay)
    box = (VIDEO_W // 2 - 520, VIDEO_H // 2 - 150, VIDEO_W // 2 + 520, VIDEO_H // 2 + 150)
    d.rounded_rectangle(box, radius=24, fill=(15, 16, 20, 225))
    img = Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")
    d = ImageDraw.Draw(img)
    x0, y0 = box[0] + 40, box[1] + 30
    d.text((x0, y0), f"영상 전체 판정 (1초 구간 {judge['windows']}개의 확률 평균)", font=font(28), fill=MUTED)
    color = STATE_STYLE["correct" if judge["correct"] else "wrong"][0]
    d.text((x0, y0 + 56), f"예측  {ko_en(judge['pred'])}  {judge['confidence'] * 100:.0f}%", font=font(48, True),
           fill=WHITE)
    d.text((x0, y0 + 130), f"정답  {ko_en(judge['label'])}", font=font(36), fill=WHITE)
    d.rounded_rectangle([box[2] - 220, y0 + 120, box[2] - 40, y0 + 190], radius=14, fill=color)
    d.text((box[2] - 182, y0 + 128), "맞음" if judge["correct"] else "틀림", font=font(42, True), fill=WHITE)
    return to_bgr(img)


def intro_frame(classes, n_videos):
    img = Image.new("RGB", (OUT_W, OUT_H), BG)
    d = ImageDraw.Draw(img)
    d.text((160, 200), "주방 조리 동작 인식 데모", font=font(72, True), fill=WHITE)
    d.text((160, 310), f"학습에 쓰지 않은 테스트 영상 {n_videos}개", font=font(36), fill=MUTED)
    d.text((160, 420), "분류하는 동작", font=font(32), fill=MUTED)
    for k, c in enumerate(classes):
        y = 480 + k * 80
        d.rounded_rectangle([160, y, 210, y + 50], radius=10, fill=CLASS_COLORS[c])
        d.text((240, y), ko_en(c), font=font(44, True), fill=WHITE)
    d.text((160, 840), "아래 띠: 초록 = 맞음 · 빨강 = 틀림 · 회색 = 라벨 없음 또는 예측 안 함", font=font(30), fill=MUTED)
    d.text((160, 890), "손 표시: 노랑 = 오른손 칸 · 하늘색 = 왼손 칸", font=font(30), fill=MUTED)
    return to_bgr(img)


def longest_run_middle(state, key, kept):
    best, start, best_len = None, None, 0
    for t in range(len(state) + 1):
        on = t < len(state) and state[t] == key and kept[t]
        if on and start is None:
            start = t
        elif not on and start is not None:
            if t - start > best_len:
                best, best_len = (start + t) // 2, t - start
            start = None
    return best


class Writer:
    def __init__(self, path, fps):
        self.path, self.ffmpeg = Path(path), shutil.which("ffmpeg")
        if self.ffmpeg:
            cmd = [self.ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                   "-s", f"{OUT_W}x{OUT_H}", "-r", f"{fps:g}", "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                   "-crf", "23", "-preset", "medium", "-movflags", "+faststart", str(self.path)]
            self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
            self.codec = "H.264 (ffmpeg)"
        else:
            self.tmp = Path(tempfile.gettempdir()) / f"p5_demo_{int(time.time())}.mp4"
            self.cv = cv2.VideoWriter(str(self.tmp), cv2.VideoWriter_fourcc(*"mp4v"), fps, (OUT_W, OUT_H))
            self.codec = "mp4v (OpenCV, ffmpeg 없음)"
        self.frames = 0

    def write(self, frame):
        if self.ffmpeg:
            self.proc.stdin.write(np.ascontiguousarray(frame).tobytes())
        else:
            self.cv.write(frame)
        self.frames += 1

    def close(self):
        if self.ffmpeg:
            self.proc.stdin.close()
            if self.proc.wait() != 0:
                raise SystemExit("[오류] ffmpeg가 영상을 저장하지 못했습니다")
        else:
            self.cv.release()
            shutil.move(str(self.tmp), str(self.path))


def render_clip(writer, item, index, total, snap_dir, max_frames=None):
    cap = cv2.VideoCapture(str(item["video"]))
    if not cap.isOpened():
        raise SystemExit(f"[오류] {P3.rel(item['video'])} 영상을 열 수 없습니다")
    v_fps, v_n = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    n = item["n"] if max_frames is None else min(item["n"], max_frames)
    strip = build_strip(item)
    snaps = {}
    for key in ("wrong", "correct"):
        t = longest_run_middle(item["state"], key, item["kept"])
        if t is not None and t < n:
            snaps[t] = key
    canvas = np.zeros((OUT_H, OUT_W, 3), np.uint8)
    cur, frame = -1, None
    saved = []
    for t in range(n):
        j = min(int(round(t * v_fps / item["fps"])), v_n - 1)
        while cur < j:
            ok, f = cap.read()
            if not ok:
                break
            frame, cur = f, cur + 1
        if frame is None:
            raise SystemExit(f"[오류] {item['name']}: 영상 프레임을 읽지 못했습니다")
        vid = cv2.resize(frame, (VIDEO_W, VIDEO_H), interpolation=cv2.INTER_AREA)
        canvas[:VIDEO_H, :VIDEO_W] = draw_hands(vid, item, t)
        canvas[:VIDEO_H, VIDEO_W:] = to_bgr(draw_panel(item, t, index, total))
        canvas[VIDEO_H:] = to_bgr(strip_with_marker(strip, t, item["n"]))
        writer.write(canvas)
        if t in snaps:
            path = snap_dir / f"{item['name']}_{snaps[t]}_{t / item['fps']:.1f}s.png"
            Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)).save(path)
            saved.append(path)
    cap.release()
    judge = video_judgement(item)
    if judge is not None:
        last = draw_judgement(canvas, judge)
        for _ in range(int(HOLD_SEC * item["fps"])):
            writer.write(last)
        path = snap_dir / f"{item['name']}_judgement.png"
        Image.fromarray(cv2.cvtColor(last, cv2.COLOR_BGR2RGB)).save(path)
        saved.append(path)
    return saved


def frames_table(item):
    classes = item["classes"]
    df = pd.DataFrame({"video": item["name"], "label": item["label"], "frame": np.arange(item["n"]),
                       "sec": np.round(np.arange(item["n"]) / item["fps"], 3), "kept": item["kept"],
                       "state": item["state"],
                       "pred": [classes[p] if p >= 0 else "" for p in item["pred"]],
                       "confidence": np.round(np.nanmax(np.where(np.isnan(item["probs"]), -1, item["probs"]), axis=1), 4)})
    df.loc[df["pred"] == "", "confidence"] = np.nan
    for k, c in enumerate(classes):
        df[f"p_{c}"] = np.round(item["probs"][:, k], 4)
    for k, hand in enumerate(HAND_SLOTS):
        df[f"{hand}_valid"] = item["valid"][:, k].astype(int)
    return df


def main():
    parser = argparse.ArgumentParser(description="최종 모델의 예측을 테스트 영상 위에 그려 데모 MP4를 만든다")
    parser.add_argument("--run", default="gru_base_wrist_final", help="p3 --final의 실행 이름")
    parser.add_argument("--videos", nargs="*", help="이 영상들만 (이름, 확장자 없이). 기본: 테스트 영상 전체")
    parser.add_argument("--max-sec", type=float, help="빠른 확인용: 영상마다 앞부분 이 초만 그린다")
    parser.add_argument("--no-video", action="store_true", help="영상은 만들지 않고 frames.csv, videos.csv만")
    parser.add_argument("--out", help="출력 폴더 (기본: results/demo/<실행>)")
    args = parser.parse_args()

    run_dir = RUNS_DIR / args.run
    with open(run_dir / "summary.json", encoding="utf-8") as f:
        final = json.load(f)
    dataset_dir = DATASET_DIR / final["dataset"]["name"]
    cfg = A.load_config(dataset_dir)
    models = P4.load_final_models(run_dir)
    ckpt = models[0][2]
    if cfg["features"] != ckpt.get("features", cfg["features"]) or cfg["seq_length"] != ckpt["seq_length"]:
        raise SystemExit("[오류] 데이터셋 설정(좌표 방식, 구간 길이)이 최종 모델과 다릅니다")

    items = find_test_videos(args.videos, need_video=not args.no_video)
    if not items:
        raise SystemExit("[오류] 테스트 영상이 없습니다 (data/processed_test"
                         + ("" if args.no_video else ", data/test_videos") + ")")
    leaked = sorted({it["name"] for it in items} & set(ckpt["train_videos"]))
    if leaked:
        raise SystemExit(f"[오류] 학습에 쓴 영상은 데모에 쓰지 않습니다: {', '.join(leaked)}")

    out_dir = Path(args.out) if args.out else DEMO_DIR / args.run
    snap_dir = out_dir / "snapshots"
    (out_dir if args.no_video else snap_dir).mkdir(parents=True, exist_ok=True)
    start = time.time()

    trims = P2.load_trim(TRIM_CSV)
    print(f"===== 데모: '{args.run}' ({ckpt['model']}, 시드 {len(models)}개 평균), 테스트 영상 {len(items)}개 =====")
    for it in items:
        predict_video(it, models, ckpt, cfg, trims)

    frames = pd.concat([frames_table(it) for it in items], ignore_index=True)
    frames.to_csv(out_dir / "frames.csv", index=False, encoding="utf-8-sig")
    judges = pd.DataFrame([j for j in (video_judgement(it) for it in items) if j is not None])
    judges.to_csv(out_dir / "videos.csv", index=False, encoding="utf-8-sig")
    check = compare_with_p4(pd.concat([it["windows"] for it in items], ignore_index=True), run_dir, ckpt["classes"])

    for it in items:
        st = pd.Series(it["state"])[it["kept"]]
        labeled = st.isin(["correct", "wrong"])
        acc = (st == "correct").sum() / max(labeled.sum(), 1) * 100
        j = video_judgement(it)
        print(f"  {it['name']:18s} {it['n'] / it['fps']:5.1f}초 | 라벨 있는 프레임 중 맞음 {acc:5.1f}% "
              f"(예측 안 함 {(~labeled).sum()}프레임) | 영상 판정 {j['pred'] if j else '-'}"
              + ("" if j is None or j["correct"] else "  <- 틀림"))
    if check is None:
        print("  [안내] p4 결과(test_predictions.csv)가 없어서 확률 비교를 건너뜁니다")
    elif check["missing"]:
        print(f"  [경고] p4와 구간이 {check['missing']}개 맞지 않습니다. 데이터셋을 다시 만든 뒤 p4를 다시 실행했는지 확인하세요")
    else:
        flag = "같음" if check["max_diff"] < 1e-4 else "[경고] 다름"
        print(f"  p4와 비교: 테스트 구간 {check['windows']}개의 확률 최대 차이 {check['max_diff']:.2e} -> {flag}")

    if not args.no_video:
        fps = items[0]["fps"]
        if any(abs(it["fps"] - fps) > 1e-6 for it in items):
            raise SystemExit("[오류] 테스트 영상의 처리 fps가 서로 다릅니다 (p1_2가 모두 30fps로 맞춰야 합니다)")
        writer = Writer(out_dir / "demo.mp4", fps)
        intro = intro_frame(ckpt["classes"], len(items))
        for _ in range(int(INTRO_SEC * fps)):
            writer.write(intro)
        saved = []
        max_frames = None if args.max_sec is None else int(args.max_sec * fps)
        for k, it in enumerate(items, 1):
            saved += render_clip(writer, it, k, len(items), snap_dir, max_frames)
            print(f"  그림 {k}/{len(items)} {it['name']} 완료 [{time.time() - start:.0f}초]")
        writer.close()
        print(f"  영상: {P3.rel(out_dir / 'demo.mp4')}  ({writer.frames / fps:.1f}초, {writer.codec})")
        print(f"  캡처 {len(saved)}장: {P3.rel(snap_dir)}/")
    print(f"\n결과 -> {P3.rel(out_dir)}/  (frames.csv, videos.csv)  [{time.time() - start:.0f}초]")


if __name__ == "__main__":
    main()
