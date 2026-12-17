"""Live laptop-camera test of the TCN + BiGRU sign model (notebook 09, 20 KArSL words).

    live/.venv/bin/python live/live_camera.py              # right-handed signer
    live/.venv/bin/python live/live_camera.py --left-handed
    live/.venv/bin/python live/live_camera.py --source some_video.mp4

Raise your hands, make ONE sign, lower your hands: the word appears. Keys are listed in the window.

The landmark code is copied from 09_BiLSTM_48_Frames.ipynb and the feature/model code from
09_TCN_BiGRU_Landmarks.ipynb. Keep them identical to the notebooks, or the model sees inputs it was not trained on.
"""
import argparse
import csv
import os
import random
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "xcb")          # the OpenCV wheel has no Wayland plugin
os.environ.setdefault("GLOG_minloglevel", "2")

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
MODEL_DIR = HERE / "models"

WORDS = {
    "0171": ("يبني", "build"), "0172": ("يكسر", "break"), "0173": ("يمشي", "walk"), "0174": ("يحب", "love"),
    "0175": ("يكره", "hate"), "0176": ("يشوي", "grill"), "0177": ("يحرث", "plow"), "0178": ("يزرع", "plant"),
    "0179": ("يسقي", "irrigate"), "0180": ("يحصد", "harvest"), "0181": ("يفكر", "think"), "0182": ("يساعد", "help"),
    "0183": ("يدخن", "smoke"), "0184": ("يدعم", "support"), "0185": ("يختار", "choose"), "0186": ("ينادي", "call"),
    "0187": ("يتنامى", "grow"), "0188": ("يصبغ", "dye"), "0189": ("يقف", "stand"), "0190": ("يستحم", "bathe"),
}

# =============================== copied from 09_BiLSTM_48_Frames.ipynb ===============================
NUM_FRAMES = 48
DETECTION_WIDTH = 960
POSE_IDS = [0, 2, 5, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
NUM_POSE, NUM_HAND = 13, 21
L_SHOULDER, R_SHOULDER, L_WRIST, R_WRIST = 7, 8, 11, 12
POSE_MIN_VISIBILITY = 0.5
NUM_POINTS = NUM_POSE + 2 * NUM_HAND
HAND0, HAND1 = NUM_POSE, NUM_POSE + NUM_HAND


def fill_nearest(valid_mask, values):
    valid = np.where(valid_mask)[0]
    if len(valid) == 0:
        return None
    out = values.copy()
    for i in range(len(values)):
        if not valid_mask[i]:
            out[i] = values[valid[np.argmin(np.abs(valid - i))]]
    return out


def assign_hand_slots(hands, wrists, width):
    n = len(hands)
    if n == 0:
        return {}
    hand_wrists = [h[0] for h in hands]
    if wrists is not None:
        def dist(i, s):
            return float(np.linalg.norm(hand_wrists[i] - wrists[s]))
        if n == 1:
            return {int(np.argmin([dist(0, 0), dist(0, 1)])): 0}
        return {0: 0, 1: 1} if dist(0, 0) + dist(1, 1) <= dist(0, 1) + dist(1, 0) else {0: 1, 1: 0}
    if n == 1:
        return {0 if hand_wrists[0][0] > width / 2 else 1: 0}
    return {0: 0, 1: 1} if hand_wrists[0][0] > hand_wrists[1][0] else {0: 1, 1: 0}


def body_normalization(pose_frames, width, height):
    centres, widths = [], []
    for pose in pose_frames:
        ls, rs = pose[L_SHOULDER], pose[R_SHOULDER]
        if (np.isfinite(ls[:2]).all() and np.isfinite(rs[:2]).all()
                and ls[2] >= POSE_MIN_VISIBILITY and rs[2] >= POSE_MIN_VISIBILITY):
            centres.append((ls[:2] + rs[:2]) / 2)
            widths.append(np.linalg.norm(ls[:2] - rs[:2]))
    if len(centres) >= 3 and np.median(widths) > 1:
        cx, cy = np.median(np.array(centres), axis=0)
        return float(cx), float(cy), float(np.median(widths))
    return width / 2, 0.45 * height, 0.14 * width


def build_landmark_array(pose_frames, hand_frames, width, height):
    n = len(pose_frames)
    cx, cy, scale = body_normalization(pose_frames, width, height)
    wrist_valid = np.array([np.isfinite(p[[L_WRIST, R_WRIST], :2]).all() for p in pose_frames])
    wrists_filled = fill_nearest(wrist_valid, np.array([p[[L_WRIST, R_WRIST], :2] for p in pose_frames]))
    out = np.full((n, NUM_POINTS, 3), np.nan, dtype=np.float32)
    out[:, :, 2] = 0.0
    pose_found = np.array([np.isfinite(p[:, 0]).any() for p in pose_frames])
    pose_filled = fill_nearest(pose_found, np.stack(pose_frames))
    if pose_filled is None:
        pose_filled = np.stack(pose_frames)
    for t in range(n):
        pose = pose_filled[t]
        out[t, :NUM_POSE, 0] = (pose[:, 0] - cx) / scale
        out[t, :NUM_POSE, 1] = (pose[:, 1] - cy) / scale
        out[t, :NUM_POSE, 2] = pose[:, 2]
        slots = assign_hand_slots(hand_frames[t], None if wrists_filled is None else wrists_filled[t], width)
        for slot, hand_idx in slots.items():
            start = HAND0 if slot == 0 else HAND1
            hand = hand_frames[t][hand_idx]
            out[t, start:start + NUM_HAND, 0] = (hand[:, 0] - cx) / scale
            out[t, start:start + NUM_HAND, 1] = (hand[:, 1] - cy) / scale
            out[t, start:start + NUM_HAND, 2] = 1.0
    return out


# =============================== copied from 09_TCN_BiGRU_Landmarks.ipynb ===============================
T_OUT, WIDTH, DROPOUT, TTA_VIEWS = 32, 192, 0.3, 8


def fill_time(a, valid):
    T = len(a)
    if valid.sum() == 0:
        return np.zeros_like(a)
    if valid.all():
        return a
    idx = np.where(valid)[0]
    flat = a.reshape(T, -1)
    t = np.arange(T)
    out = np.stack([np.interp(t, idx, flat[idx, j]) for j in range(flat.shape[1])], 1)
    return out.reshape(a.shape).astype(np.float32)


def clean_video(v):
    pose = v[:, :NUM_POSE, :2]
    pose = fill_time(np.nan_to_num(pose), np.isfinite(pose).all(axis=(1, 2)))
    hands, flags = [], []
    for start in (HAND0, HAND1):
        h = v[:, start:start + NUM_HAND, :2]
        ok = (v[:, start, 2] > 0) & np.isfinite(h).all(axis=(1, 2))
        hands.append(fill_time(np.nan_to_num(h), ok))
        flags.append(ok.astype(np.float32))
    return pose, np.stack(hands), np.stack(flags, 1)


def rot(deg, sx=1.0, sy=1.0):
    a = np.deg2rad(deg)
    return (np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]) * np.array([sx, sy])).astype(np.float32)


def augment(pose, hands, flags, rng):
    T = pose.shape[0]
    s = rng.uniform(0.85, 1.15)
    R = rot(rng.uniform(-12, 12), s * rng.uniform(0.92, 1.08), s)
    shift = rng.normal(0, 0.08, 2).astype(np.float32)
    pose = pose @ R.T + shift
    hands = hands @ R.T + shift
    for k in range(2):
        wrist = hands[k][:, :1]
        hands[k] = (hands[k] - wrist) @ rot(rng.uniform(-15, 15), *(rng.uniform(0.9, 1.1, 1).repeat(2))).T + wrist
    keep = rng.uniform(0.75, 1.0)
    a = int(rng.uniform(0, 1 - keep) * (T - 1))
    b = max(min(T - 1, a + int(keep * (T - 1))), a + 2)
    pose, hands, flags = pose[a:b + 1], hands[:, a:b + 1], flags[a:b + 1]
    pose = pose + rng.normal(0, 0.01, pose.shape).astype(np.float32)
    hands = hands + rng.normal(0, 0.01, hands.shape).astype(np.float32)
    return pose, hands, flags


def resample(a, n):
    T = a.shape[0]
    src = np.linspace(0, T - 1, n)
    lo = np.floor(src).astype(int); hi = np.minimum(lo + 1, T - 1)
    w = (src - lo).reshape(-1, *([1] * (a.ndim - 1)))
    return a[lo] * (1 - w) + a[hi] * w


def video_features(pose, hands, flags):
    pose = resample(pose, T_OUT)
    hands = np.stack([resample(h, T_OUT) for h in hands])
    flags = resample(flags, T_OUT)
    T = T_OUT
    f = [pose.reshape(T, -1)]
    for k in range(2):
        h = hands[k]
        wrist = h[:, 0]
        size = np.linalg.norm(h[:, 9] - h[:, 0], axis=1, keepdims=True) + 1e-3
        shape = (h - wrist[:, None]) / size[:, None]
        tips = shape[:, [4, 8, 12, 16, 20]]
        f += [
            wrist,
            wrist - pose[:, L_SHOULDER + k],
            shape.reshape(T, -1),
            np.linalg.norm(tips[:, :1] - tips[:, 1:], axis=2),
            np.gradient(wrist, axis=0) * 5,
            np.gradient(tips.reshape(T, -1), axis=0),
        ]
    f.append(np.linalg.norm(hands[0][:, 0] - hands[1][:, 0], axis=1, keepdims=True))
    f.append(flags)
    return np.concatenate(f, 1).astype(np.float32)


class TCNBiGRU(nn.Module):
    def __init__(self, in_dim, n_classes, width=WIDTH, dropout=DROPOUT):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(in_dim, width), nn.LayerNorm(width), nn.GELU(), nn.Dropout(dropout))
        self.tcn = nn.ModuleList([
            nn.Sequential(nn.Conv1d(width, width, 5, padding=2 * d, dilation=d),
                          nn.BatchNorm1d(width), nn.GELU(), nn.Dropout(dropout))
            for d in (1, 2, 4)
        ])
        self.gru = nn.GRU(width, width // 2, batch_first=True, bidirectional=True)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * width, n_classes))

    def forward(self, x):
        h = self.proj(x).transpose(1, 2)
        for block in self.tcn:
            h = h + block(h)
        h, _ = self.gru(h.transpose(1, 2))
        return self.head(torch.cat([h.mean(1), h.max(1).values], 1))


# =============================== live part ===============================
class SignClassifier:
    """Seed ensemble + test-time augmentation, as in the notebook's predict()."""

    def __init__(self, paths):
        self.members = []
        for p in paths:
            ck = torch.load(p, map_location="cpu", weights_only=False)      # our own files; they hold numpy arrays
            model = TCNBiGRU(ck["feature_dim"], len(ck["classes"])).eval()
            model.load_state_dict(ck["state_dict"])
            self.members.append((model, ck["mean"], ck["std"]))
            self.classes = [str(c) for c in ck["classes"]]

    @torch.no_grad()
    def __call__(self, landmarks):
        """(frames, 55, 3) body-normalised landmarks -> probabilities over self.classes."""
        pose, hands, flags = clean_video(landmarks)
        rng = np.random.default_rng(0)
        X = np.stack([video_features(pose, hands, flags)]
                     + [video_features(*augment(pose, hands.copy(), flags, rng)) for _ in range(TTA_VIEWS)])
        return np.mean([F.softmax(m(torch.from_numpy((X - mean) / std).float()), 1).numpy().mean(0)
                        for m, mean, std in self.members], 0)


MIN_HAND_SEEN = 0.3          # share of the frames in which a raised hand must be found


class Detector:
    """MediaPipe Hands + Pose with the extraction notebook's settings, run in parallel on each frame."""

    def __init__(self):
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision
        self.mp = mp
        conf = 0.3
        self.hand_lm = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(MODEL_DIR / "hand_landmarker.task")),
            running_mode=vision.RunningMode.VIDEO, num_hands=2, min_hand_detection_confidence=conf,
            min_hand_presence_confidence=conf, min_tracking_confidence=conf))
        self.pose_lm = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(MODEL_DIR / "pose_landmarker_lite.task")),
            running_mode=vision.RunningMode.VIDEO, num_poses=1, min_pose_detection_confidence=conf,
            min_pose_presence_confidence=conf, min_tracking_confidence=conf))
        self.pool = ThreadPoolExecutor(1)
        self.last_ts = -1

    def __call__(self, frame_bgr, t):
        h, w = frame_bgr.shape[:2]
        ts = self.last_ts = max(int(t * 1000), self.last_ts + 1)
        image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        hand_job = self.pool.submit(self.hand_lm.detect_for_video, image, ts)
        pose_result = self.pose_lm.detect_for_video(image, ts)
        pose = np.full((NUM_POSE, 3), np.nan)
        pose[:, 2] = 0.0
        if pose_result.pose_landmarks:
            for k, idx in enumerate(POSE_IDS):
                lm = pose_result.pose_landmarks[0][idx]
                pose[k] = [lm.x * w, lm.y * h, 1.0 if lm.visibility is None else lm.visibility]
        hands = [np.array([[lm.x * w, lm.y * h] for lm in hand]) for hand in hand_job.result().hand_landmarks[:2]]
        return pose, hands

    def close(self):
        self.pool.shutdown()
        self.hand_lm.close()
        self.pose_lm.close()


def shoulders(pose):
    """(centre x, centre y, width) in pixels, or None if the shoulders are not clearly visible."""
    ls, rs = pose[L_SHOULDER], pose[R_SHOULDER]
    if not np.isfinite(pose[[L_SHOULDER, R_SHOULDER], :2]).all() or min(ls[2], rs[2]) < POSE_MIN_VISIBILITY:
        return None
    width = float(np.linalg.norm(ls[:2] - rs[:2]))
    return ((ls[0] + rs[0]) / 2, (ls[1] + rs[1]) / 2, width) if width > 1 else None


def hand_height(pose):
    """Height of the higher wrist in shoulder widths below the shoulders (smaller = higher); inf if unseen."""
    body = shoulders(pose)
    if body is None:
        return np.inf
    ys = [(pose[k, 1] - body[1]) / body[2] for k in (L_WRIST, R_WRIST) if pose[k, 2] >= POSE_MIN_VISIBILITY]
    return min(ys, default=np.inf)


class Segmenter:
    """Cuts one sign out of the stream: it starts when a hand rises above the rest line and ends when both are below.

    The KArSL clips start and end with the hands already in signing position, so the raising and the lowering
    are trimmed off before the clip goes to the model.
    """
    END_AFTER = 0.25          # seconds below the line before the sign is over
    MIN_SECONDS, MAX_SECONDS = 0.4, 5.0

    def __init__(self, rest_line=1.0):
        self.rest_line = rest_line
        self.reset()

    def reset(self):
        self.active, self.need_rest = False, False
        self.frames, self.below_since = [], None

    def push(self, t, pose, hands):
        """Add one frame. Returns the trimmed list of (t, pose, hands) when a sign has just finished, else None."""
        height = hand_height(pose)
        if self.need_rest:                                    # after a timeout: wait until the hands go down
            self.need_rest = height < self.rest_line + 0.1
            return None
        if not self.active:
            if height < self.rest_line - 0.1:
                self.active, self.frames, self.below_since = True, [(t, pose, hands)], None
            return None

        self.frames.append((t, pose, hands))
        if height > self.rest_line:
            self.below_since = t if self.below_since is None else self.below_since
        else:
            self.below_since = None
        dropped = self.below_since is not None and t - self.below_since >= self.END_AFTER
        timeout = t - self.frames[0][0] >= self.MAX_SECONDS
        if not (dropped or timeout):
            return None
        clip = [f for f in self.frames if self.below_since is None or f[0] < self.below_since]
        self.reset()
        self.need_rest = not dropped
        clip = self.trim(clip, lowered=dropped)
        return clip if len(clip) >= 6 and clip[-1][0] - clip[0][0] >= self.MIN_SECONDS else None

    @staticmethod
    def trim(clip, lowered=True, limit=0.6):
        if len(clip) < 8:
            return clip
        t = np.array([f[0] for f in clip])
        y = np.array([hand_height(f[1]) for f in clip])
        ok = np.isfinite(y)
        y = np.interp(t, t[ok], y[ok])
        up = -np.gradient(y, t)                               # upward speed, shoulder widths per second

        def settle(speed, seconds):
            # first frame, within `limit`, where the fast initial movement has died down to 30% of its peak
            n = int(np.searchsorted(seconds, limit))
            if n < 2:
                return 0
            peak = int(np.argmax(speed[:n // 2 + 1]))
            if speed[peak] < 1.0:
                return 0
            slow = np.where(speed[peak:n] < 0.3 * speed[peak])[0]
            return peak + int(slow[0]) if len(slow) else n - 1

        a = settle(up, t - t[0])
        b = len(clip) - (settle(up[::-1] * -1, t[-1] - t[::-1]) if lowered else 0)
        return clip[a:b] if b - a >= 6 else clip


def clip_to_landmarks(clip, width, height):
    """Pick 48 evenly spaced moments of the clip (as the extraction did) and normalise them to the body."""
    t = np.array([f[0] for f in clip])
    wanted = np.linspace(t[0], t[-1], NUM_FRAMES)
    idx = np.abs(t[None] - wanted[:, None]).argmin(1)
    return build_landmark_array([clip[i][1] for i in idx], [clip[i][2] for i in idx], width, height)


def unseen_hand(landmarks, rest_line):
    """True if a raised arm's hand was found in too few frames.

    A hand that is never found is filled with zeros (= shoulder height), which the model reads as 'dye' or 'plant'.
    """
    for wrist, start in ((L_WRIST, HAND0), (R_WRIST, HAND1)):
        raised = landmarks[:, wrist, 1] < rest_line - 0.2
        if raised.mean() > 0.5 and (landmarks[raised, start, 2] > 0).mean() < MIN_HAND_SEEN:
            return True
    return False


def place_resting_hand(landmarks):
    """Put a hand that was never found (usually resting out of view) at its arm's wrist, with the average shape.

    hand_offsets.npy: median hand points relative to the Pose wrist over the 2,974 KArSL videos, per hand.
    """
    out = landmarks.copy()
    for (wrist, start), offset in zip(((L_WRIST, HAND0), (R_WRIST, HAND1)), np.load(MODEL_DIR / "hand_offsets.npy")):
        if not (out[:, start, 2] > 0).any():
            out[:, start:start + NUM_HAND, :2] = out[:, wrist:wrist + 1, :2] + offset
            out[:, start:start + NUM_HAND, 2] = 1.0
    return out


class Source:
    """Newest frame from a camera (old ones are dropped, so there is no lag), or every frame of a video file."""

    def __init__(self, source):
        self.is_file = not str(source).isdigit()
        self.cap = cv2.VideoCapture(str(source)) if self.is_file else cv2.VideoCapture(int(source), cv2.CAP_V4L2)
        if not self.cap.isOpened():
            raise SystemExit(f"Cannot open '{source}'. Is another program using the camera? Try --source 1 or 2.")
        self.n, self.error, self.running = 0, False, True
        if self.is_file:
            self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
            return
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))      # 1280x720 is 30 fps only as MJPG
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        self.cap.set(cv2.CAP_PROP_FPS, 30)
        self.latest, self.cond = None, threading.Condition()
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _loop(self):
        while self.running:
            ok, frame = self.cap.read()
            with self.cond:
                if ok:
                    self.latest = (time.monotonic(), frame)
                else:
                    self.error = True
                self.cond.notify()
            if not ok:
                return

    def read(self):
        """(time in seconds, frame), or None at the end of the file / if the camera stops."""
        if self.is_file:
            ok, frame = self.cap.read()
            self.n += 1
            return (self.n / self.fps, frame) if ok else None
        with self.cond:
            self.cond.wait_for(lambda: self.latest is not None or self.error, timeout=5)
            item, self.latest = self.latest, None
        return item

    def close(self):
        self.running = False
        if not self.is_file:
            self.thread.join(timeout=2)
        self.cap.release()


# ---------- Drawing ----------
BG, FG, DIM, GREEN, AMBER, BLUE = (24, 26, 32), (240, 240, 240), (150, 155, 165), (70, 200, 120), (240, 180, 60), (90, 160, 250)
PANEL_W = 380
BONES = [(7, 8), (7, 9), (9, 11), (8, 10), (10, 12)]
FINGERS = [[0, 1, 2, 3, 4], [0, 5, 6, 7, 8], [5, 9, 10, 11, 12], [9, 13, 14, 15, 16], [13, 17, 18, 19, 20], [0, 17]]


def font(size, arabic=False):
    names = (["truetype/noto/NotoSansArabic-Bold.ttf", "truetype/noto/NotoNaskhArabic-Bold.ttf"] if arabic else []) \
        + ["truetype/dejavu/DejaVuSans.ttf"]                  # DejaVu also covers Arabic
    for name in names:
        if (Path("/usr/share/fonts") / name).exists():
            return ImageFont.truetype(str(Path("/usr/share/fonts") / name), size)
    return ImageFont.load_default(size)


class Screen:
    def __init__(self):
        self.ar_big, self.ar, self.ar_small = font(54, True), font(24, True), font(17, True)
        self.big, self.mid, self.small = font(24), font(17), font(13)
        self.key, self.panel = None, None

    def draw_panel(self, height, state):
        """Right-hand panel. Only re-rendered when something in it changed."""
        key = (height, repr(state))
        if key == self.key:
            return self.panel
        img = Image.new("RGB", (PANEL_W, height), BG)
        d = ImageDraw.Draw(img)
        y = 14
        if state["target"]:
            ar, en = WORDS[state["target"]]
            d.text((16, y), f"TEST  {state['score'][0]}/{state['score'][1]} correct   sign this:", font=self.small, fill=AMBER)
            d.text((16, y + 24), en, font=self.big, fill=AMBER)
            d.text((PANEL_W - 16, y + 18), ar, font=self.ar, fill=AMBER, anchor="ra")
            y += 68
        if state["top"]:
            cls, p = state["top"][0]
            sure = state["sure"]
            ar, en = WORDS[cls]
            d.text((PANEL_W // 2, y + 40), ar, font=self.ar_big, fill=GREEN if sure else DIM, anchor="mm")
            d.text((PANEL_W // 2, y + 92), en if sure else f"not sure (maybe {en})", font=self.big if sure else self.mid,
                   fill=FG if sure else DIM, anchor="mm")
            y += 120
            for cls, p in state["top"]:
                d.text((16, y), WORDS[cls][1], font=self.small, fill=FG)
                d.rectangle((100, y + 2, 310, y + 14), fill=(50, 54, 64))
                d.rectangle((100, y + 2, 100 + int(210 * p), y + 14), fill=BLUE)
                d.text((318, y), f"{p * 100:.0f}%", font=self.small, fill=FG)
                y += 22
        else:
            lines = ("I could not see", "your hand. Try again:", "more light, move back.") if state["problem"] else \
                ("Raise your hands,", "make ONE sign,", "then lower your hands.")
            for line in lines:
                d.text((16, y), line, font=self.big, fill=FG)
                y += 34
        y += 8
        if state["history"]:
            d.text((PANEL_W - 16, y), " ← ".join(WORDS[c][0] for c in state["history"]), font=self.ar_small, fill=AMBER,
                   anchor="ra")
        y = max(y + 20, height - 250)
        d.text((16, y), "Words the model knows", font=self.small, fill=DIM)
        for i, (ar, en) in enumerate(WORDS.values()):
            x, yy = 16 + 182 * (i % 2), y + 18 + 18 * (i // 2)
            d.text((x, yy), en, font=self.small, fill=FG)
            d.text((x + 160, yy - 5), ar, font=self.ar_small, fill=DIM, anchor="ra")
        hand = "left" if state["left_handed"] else "right"
        d.text((16, height - 38), f"H {hand}-handed   T test mode   N next word", font=self.small, fill=DIM)
        d.text((16, height - 20), "C clear   +/- rest line   Q quit", font=self.small, fill=DIM)
        self.key, self.panel = key, cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)
        return self.panel

    @staticmethod
    def draw_video(view, pose, hands, flipped_back, rest_line, recording, message, fps):
        """view: mirrored picture. flipped_back: landmarks come from the un-mirrored picture."""
        h, w = view.shape[:2]
        fx = (lambda p: (int(w - 1 - p[0]) if flipped_back else int(p[0]), int(p[1])))
        colour = (60, 60, 230) if recording else (120, 200, 70)
        if np.isfinite(pose[:, :2]).all():
            for a, b in BONES:
                if min(pose[a, 2], pose[b, 2]) >= POSE_MIN_VISIBILITY:
                    cv2.line(view, fx(pose[a]), fx(pose[b]), (200, 200, 200), 2, cv2.LINE_AA)
        for hand in hands:
            for chain in FINGERS:
                cv2.polylines(view, [np.array([fx(hand[i]) for i in chain])], False, colour, 2, cv2.LINE_AA)
        body = shoulders(pose)
        if body:
            y = int(body[1] + rest_line * body[2])
            if y < h:
                cv2.line(view, (0, y), (w, y), (60, 180, 240), 1, cv2.LINE_AA)
                cv2.putText(view, "rest line: hands below = not signing", (10, y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                            (60, 180, 240), 1, cv2.LINE_AA)
        cv2.rectangle(view, (0, 0), (w, 34), (32, 26, 24), -1)
        cv2.putText(view, message, (12, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (240, 240, 240), 1, cv2.LINE_AA)
        cv2.putText(view, f"{fps:.0f} fps", (w - 70, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (165, 155, 150), 1, cv2.LINE_AA)
        if recording:
            cv2.rectangle(view, (0, 0), (w - 1, h - 1), colour, 4)


def framing_hint(pose, width, height):
    """KArSL signers have shoulders about 14% of the picture width, with the waist in view."""
    body = shoulders(pose)
    if body is None:
        return "I cannot see both shoulders - step into view"
    if body[2] / width > 0.24 or body[1] + 1.1 * body[2] > height:
        return "Move back (or tilt the screen) until your waist is visible"
    if body[2] / width < 0.07:
        return "Come closer"
    return None


def window_open(window):
    try:
        return cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) >= 1
    except cv2.error:                                         # the Qt build raises once the window has been closed
        return False


def main():
    ap = argparse.ArgumentParser(description="Live camera test of the TCN + BiGRU sign model")
    ap.add_argument("--source", default="0", help="camera number (default 0) or a video file")
    ap.add_argument("--left-handed", action="store_true", help="you sign with your left hand")
    ap.add_argument("--rest-line", type=float, default=1.0, help="rest line, in shoulder widths below the shoulders")
    ap.add_argument("--min-confidence", type=float, default=0.5, help="below this the answer is shown as 'not sure'")
    ap.add_argument("--models", default=str(MODEL_DIR / "tcn_bigru"), help="folder with model_seed*.pt")
    args = ap.parse_args()

    torch.set_num_threads(4)
    weights = sorted(Path(args.models).glob("model_seed*.pt"))
    if not weights:
        raise SystemExit(f"No model_seed*.pt in {args.models}. Copy them from TCN_BiGRU_Results/official on Drive.")
    classifier, detector, source = SignClassifier(weights), Detector(), Source(args.source)
    print(f"{len(weights)} models loaded. Raise your hands, make one sign, lower your hands. Q quits.")

    seg, screen, window = Segmenter(args.rest_line), Screen(), "KArSL live - TCN + BiGRU"
    state = {"top": [], "sure": False, "history": [], "left_handed": args.left_handed, "target": None, "score": (0, 0),
             "problem": False}
    tests, queue, times = [], [], deque(maxlen=30)

    def next_target():
        if not queue:
            queue.extend(random.sample(classifier.classes, len(classifier.classes)))
        state["target"] = queue.pop()

    cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
    try:
        while (item := source.read()) is not None:
            t, frame = item
            h, w = frame.shape[:2]
            frame = cv2.resize(frame, (DETECTION_WIDTH, round(h * DETECTION_WIDTH / w)), interpolation=cv2.INTER_AREA)
            h, w = frame.shape[:2]
            mirrored = cv2.flip(frame, 1)
            light = float(frame[::8, ::8].mean())
            # The KArSL videos are mirrored: a right-handed signer's active hand is on the picture's right side.
            # So a right-handed user is shown to the model mirrored, a left-handed one as the camera sees them.
            pose, hands = detector(frame if state["left_handed"] else mirrored, t)
            clip = seg.push(t, pose, hands)
            if clip:
                landmarks = clip_to_landmarks(clip, w, h)
                seen = [(landmarks[:, s, 2] > 0).mean() * 100 for s in (HAND0, HAND1)]
                info = (f"({clip[-1][0] - clip[0][0]:.1f}s, {len(clip)} frames, main/other hand seen "
                        f"{seen[0]:.0f}/{seen[1]:.0f}%, light {light:.0f}, "
                        f"shoulders {body_normalization([f[1] for f in clip], w, h)[2] / w * 100:.0f}% of picture)")
            if clip and unseen_hand(landmarks, seg.rest_line):
                state["top"], state["problem"] = [], True
                print(f"   no answer: hand not visible   {info}")
            elif clip:
                state["problem"] = False
                probs = classifier(place_resting_hand(landmarks))
                order = probs.argsort()[::-1][:3]
                state["top"] = [(classifier.classes[i], round(float(probs[i]), 3)) for i in order]
                best, p = state["top"][0]
                state["sure"] = p >= args.min_confidence
                if state["sure"]:
                    state["history"] = (state["history"] + [best])[-6:]
                print(f"{WORDS[best][1]:>9} {p * 100:3.0f}%   {info}"
                      + (f"   asked: {WORDS[state['target']][1]}" if state["target"] else ""))
                if state["target"]:
                    tests.append((state["target"], best, p))
                    state["score"] = (sum(a == b for a, b, _ in tests), len(tests))
                    next_target()

            times.append(time.monotonic())
            fps = (len(times) - 1) / max(times[-1] - times[0], 1e-6)
            message = "SIGNING... lower your hands when done" if seg.active else \
                "Too long - lower your hands" if seg.need_rest else "Too dark - turn on a light" if light < 50 else framing_hint(pose, w, h) or "Ready"
            if len(hands) == 0 and hand_height(pose) < seg.rest_line:
                message = "I cannot see your hand - more light, slower, or move back"
            screen.draw_video(mirrored, pose, hands, state["left_handed"], seg.rest_line, seg.active, message, fps)
            cv2.imshow(window, np.hstack([mirrored, screen.draw_panel(h, state)]))

            key = cv2.waitKey(1) & 0xFF
            key = ord(chr(key).lower()) if key < 128 else key
            if key in (ord("q"), 27) or not window_open(window):
                break
            if key == ord("h"):
                state["left_handed"] = not state["left_handed"]
                seg.reset()
            elif key == ord("c"):
                state["top"], state["history"] = [], []
            elif key == ord("t"):
                if state["target"]:
                    state["target"] = None
                else:
                    next_target()
            elif key == ord("n") and state["target"]:
                next_target()
            elif key in (ord("+"), ord("="), ord("-")):       # + moves the line up the picture
                seg.rest_line = float(np.clip(seg.rest_line + (0.05 if key == ord("-") else -0.05), 0.4, 1.8))
    finally:
        source.close()
        detector.close()
        cv2.destroyAllWindows()

    if source.error:
        print("The camera stopped sending pictures.")
    if tests:
        out = HERE / "results" / time.strftime("test_%Y%m%d_%H%M%S.csv")
        out.parent.mkdir(exist_ok=True)
        with open(out, "w", newline="") as f:
            csv.writer(f).writerows([("asked", "predicted", "confidence", "correct")]
                                    + [(WORDS[a][1], WORDS[b][1], p, a == b) for a, b, p in tests])
        print(f"\nTest mode: {state['score'][0]}/{state['score'][1]} correct. Saved to {out}")


if __name__ == "__main__":
    main()
