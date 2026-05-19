"""
Hand Gesture Volume Controller
================================
Control your system volume using hand gestures via webcam.

Gesture Guide:
  - Pinch (Thumb + Index finger distance) controls volume
  - Spread fingers apart  → Volume UP
  - Bring fingers close   → Volume DOWN
  - Make a FIST           → MUTE toggle
  - Show OPEN PALM (all 5 fingers up) → Unmute / Max gesture indicator

Usage:
  python gesture_volume_controller.py

Requirements:
  pip install opencv-python mediapipe numpy

Volume Control:
  - Windows: uses pycaw
  - Linux/Mac: uses subprocess (amixer / osascript)
"""

import cv2
import numpy as np
import math
import time
import subprocess
import platform
import sys
import urllib.request
from pathlib import Path
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.vision.core import image as mp_image

# ─────────────────────────────────────────
#  Platform-specific volume control setup
# ─────────────────────────────────────────
OS = platform.system()

def set_volume(level_percent: float):
    """Set system volume. level_percent: 0.0 to 100.0"""
    level_percent = max(0.0, min(100.0, level_percent))
    if OS == "Windows":
        try:
            from pycaw.pycaw import AudioUtilities
            devices = AudioUtilities.GetSpeakers()
            volume = devices.EndpointVolume
            volume.SetMasterVolumeLevelScalar(level_percent / 100.0, None)
        except Exception as e:
            print(f"[Windows volume error] {e}")
    elif OS == "Darwin":  # macOS
        try:
            subprocess.run(["osascript", "-e", f"set volume output volume {int(level_percent)}"], check=True)
        except Exception as e:
            print(f"[macOS volume error] {e}")
    else:  # Linux
        try:
            subprocess.run(["amixer", "-q", "sset", "Master", f"{int(level_percent)}%"], check=True)
        except Exception:
            try:
                subprocess.run(["pactl", "set-sink-volume", "@DEFAULT_SINK@", f"{int(level_percent)}%"], check=True)
            except Exception as e:
                print(f"[Linux volume error] {e}")

def mute_volume(mute: bool):
    """Mute or unmute system volume."""
    if OS == "Windows":
        try:
            from pycaw.pycaw import AudioUtilities
            devices = AudioUtilities.GetSpeakers()
            volume = devices.EndpointVolume
            volume.SetMute(1 if mute else 0, None)
        except Exception as e:
            print(f"[Windows mute error] {e}")
    elif OS == "Darwin":
        val = "true" if mute else "false"
        subprocess.run(["osascript", "-e", f"set volume output muted {val}"], check=True)
    else:  # Linux
        state = "off" if mute else "on"
        try:
            subprocess.run(["amixer", "-q", "sset", "Master", state], check=True)
        except Exception:
            try:
                action = "1" if mute else "0"
                subprocess.run(["pactl", "set-sink-mute", "@DEFAULT_SINK@", action], check=True)
            except Exception as e:
                print(f"[Linux mute error] {e}")


# ─────────────────────────────────────────
#  MediaPipe Task Model Setup
# ─────────────────────────────────────────

MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
MODEL_FILENAME = "hand_landmarker.task"


def download_model(model_path: Path, url: str):
    if model_path.exists():
        return
    print(f"[INFO] Downloading MediaPipe model to {model_path} ...")
    try:
        urllib.request.urlretrieve(url, model_path)
        print("[INFO] Model downloaded.")
    except Exception as e:
        print(f"[ERROR] Failed to download MediaPipe model: {e}")
        raise


def patch_mediapipe_free_symbol():
    try:
        import ctypes
        import ctypes.util
        import mediapipe.tasks.python.core.mediapipe_c_bindings as mp_bindings

        if mp_bindings._shared_lib is not None and not hasattr(mp_bindings._shared_lib, "free"):
            crt_name = ctypes.util.find_library("c") or "msvcrt"
            crt = ctypes.CDLL(crt_name)
            free_func = crt.free
            free_func.argtypes = [ctypes.c_void_p]
            free_func.restype = None
            setattr(mp_bindings._shared_lib, "free", free_func)
    except Exception:
        pass


def create_hand_landmarker():
    model_path = Path(__file__).resolve().parent / MODEL_FILENAME
    download_model(model_path, MODEL_URL)
    base_options = BaseOptions(model_asset_path=str(model_path))
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        num_hands=1,
        min_hand_detection_confidence=0.75,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.75,
    )
    try:
        return vision.HandLandmarker.create_from_options(options)
    except Exception as e:
        if "free" in str(e).lower():
            patch_mediapipe_free_symbol()
            return vision.HandLandmarker.create_from_options(options)
        raise


# ─────────────────────────────────────────
#  Hand Landmark Utilities
# ─────────────────────────────────────────

def get_landmark_point(landmarks, idx, w, h):
    lm = landmarks[idx]
    return int(lm.x * w), int(lm.y * h)

def euclidean_distance(p1, p2):
    return math.hypot(p2[0] - p1[0], p2[1] - p1[1])

def count_raised_fingers(landmarks, w, h):
    """Count how many fingers are raised (excluding thumb)."""
    tips = [8, 12, 16, 20]   # Index, Middle, Ring, Pinky tip IDs
    pips = [6, 10, 14, 18]   # Corresponding PIP joint IDs
    count = 0
    for tip, pip in zip(tips, pips):
        tip_y = landmarks[tip].y
        pip_y = landmarks[pip].y
        if tip_y < pip_y:     # tip above pip = finger up
            count += 1

    # Thumb: compare x-axis
    thumb_tip = landmarks[4]
    thumb_ip  = landmarks[3]
    if abs(thumb_tip.x - thumb_ip.x) > 0.04:
        count += 1

    return count


# ─────────────────────────────────────────
#  Drawing Utilities
# ─────────────────────────────────────────

def draw_volume_bar(frame, volume_pct, muted, h, w):
    bar_x = w - 60
    bar_top = 80
    bar_bot = h - 80
    bar_height = bar_bot - bar_top
    bar_w = 28

    # Background bar
    cv2.rectangle(frame, (bar_x, bar_top), (bar_x + bar_w, bar_bot), (40, 40, 40), -1)
    cv2.rectangle(frame, (bar_x, bar_top), (bar_x + bar_w, bar_bot), (100, 100, 100), 2)

    # Fill
    fill_h = int(bar_height * volume_pct / 100)
    fill_top = bar_bot - fill_h
    color = (0, 60, 200) if muted else (0, 200, 100)
    cv2.rectangle(frame, (bar_x, fill_top), (bar_x + bar_w, bar_bot), color, -1)

    # Volume % text
    cv2.putText(frame, f"{int(volume_pct)}%",
                (bar_x - 5, bar_bot + 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (220, 220, 220), 2)

    label = "MUTED" if muted else "VOL"
    cv2.putText(frame, label,
                (bar_x - 2, bar_top - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)

def draw_pinch_line(frame, p1, p2, volume_pct):
    mid = ((p1[0] + p2[0]) // 2, (p1[1] + p2[1]) // 2)
    cv2.line(frame, p1, p2, (0, 200, 255), 3)
    cv2.circle(frame, p1, 10, (255, 100, 0), -1)
    cv2.circle(frame, p2, 10, (255, 100, 0), -1)
    cv2.circle(frame, mid, 6, (255, 255, 255), -1)

def draw_ui_overlay(frame, gesture_label, volume_pct, muted, fps, w, h):
    # Top banner
    cv2.rectangle(frame, (0, 0), (w, 50), (20, 20, 20), -1)
    cv2.putText(frame, "Hand Gesture Volume Controller",
                (10, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (200, 200, 200), 2)
    cv2.putText(frame, f"FPS: {fps:.0f}",
                (w - 100, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (150, 150, 150), 1)

    # Gesture label box
    color_map = {
        "PINCH CONTROL": (0, 200, 255),
        "MUTED": (0, 60, 200),
        "OPEN PALM": (0, 200, 100),
        "NO HAND": (80, 80, 80),
    }
    label_color = color_map.get(gesture_label, (200, 200, 0))
    cv2.rectangle(frame, (8, h - 55), (280, h - 10), (20, 20, 20), -1)
    cv2.rectangle(frame, (8, h - 55), (280, h - 10), label_color, 2)
    cv2.putText(frame, f"Gesture: {gesture_label}",
                (14, h - 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, label_color, 2)

    # Instructions (bottom right)
    instructions = [
        "Pinch: Volume control",
        "Fist: Mute toggle",
        "Open palm: Unmute",
        "Q: Quit",
    ]
    for i, txt in enumerate(instructions):
        cv2.putText(frame, txt,
                    (w - 230, h - 10 - (len(instructions) - 1 - i) * 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (160, 160, 160), 1)


# ─────────────────────────────────────────
#  Main Controller
# ─────────────────────────────────────────

def main():
    print("="*50)
    print("  Hand Gesture Volume Controller")
    print(f"  OS Detected: {OS}")
    print("="*50)
    print("  Controls:")
    print("    Pinch (thumb+index) -> Volume")
    print("    Fist                -> Mute toggle")
    print("    Open palm           -> Unmute")
    print("    Q                   -> Quit")
    print("="*50)

    # MediaPipe setup
    try:
        hands = create_hand_landmarker()
    except Exception as e:
        print(f"[ERROR] Could not initialize MediaPipe Hand Landmarker: {e}")
        sys.exit(1)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Cannot open webcam. Check camera connection.")
        sys.exit(1)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    # Volume range for pinch distance (pixels)
    PINCH_MIN = 30    # minimum distance → 0% volume
    PINCH_MAX = 250   # maximum distance → 100% volume

    # State
    volume_pct      = 50.0
    muted           = False
    gesture_label   = "NO HAND"
    prev_time       = time.time()
    fist_cooldown   = 0.0   # prevent rapid mute toggling

    set_volume(volume_pct)

    print("[INFO] Starting main loop...")
    frame_count = 0
    while True:
        ret, frame = cap.read()
        frame_count += 1
        if frame_count % 30 == 0:  # Print every 30 frames
            print(f"[DEBUG] Processed {frame_count} frames, ret={ret}")
        if not ret:
            print("[ERROR] Failed to read frame.")
            break

        frame = cv2.flip(frame, 1)   # mirror view
        h, w, _ = frame.shape
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        image = mp_image.Image(mp_image.ImageFormat.SRGB, rgb)
        result = hands.detect(image)

        gesture_label = "NO HAND"

        if result.hand_landmarks:
            print(f"[DEBUG] Detected {len(result.hand_landmarks)} hand(s)")
            lms = result.hand_landmarks[0]
            fingers_up = count_raised_fingers(lms, w, h)

            thumb_tip  = get_landmark_point(lms, 4,  w, h)
            index_tip  = get_landmark_point(lms, 8,  w, h)

            for lm in lms:
                lm_x, lm_y = int(lm.x * w), int(lm.y * h)
                cv2.circle(frame, (lm_x, lm_y), 4, (0, 255, 0), -1)

            pinch_dist = euclidean_distance(thumb_tip, index_tip)

            # ── Fist (0-1 fingers up) → toggle mute ──
            if fingers_up <= 1:
                now = time.time()
                if now - fist_cooldown > 1.2:
                    muted = not muted
                    mute_volume(muted)
                    fist_cooldown = now
                gesture_label = "MUTED" if muted else "FIST"
                cv2.circle(frame, thumb_tip, 14, (0, 60, 200), -1)

            # ── Open palm (5 fingers) → unmute ──
            elif fingers_up == 5:
                gesture_label = "OPEN PALM"
                if muted:
                    muted = False
                    mute_volume(False)

            # ── Pinch control ──
            else:
                gesture_label = "PINCH CONTROL"
                volume_pct = np.interp(pinch_dist, [PINCH_MIN, PINCH_MAX], [0, 100])
                volume_pct = float(np.clip(volume_pct, 0, 100))
                if muted:
                    muted = False
                    mute_volume(False)
                set_volume(volume_pct)
                draw_pinch_line(frame, thumb_tip, index_tip, volume_pct)

        # ── FPS ──
        cur_time = time.time()
        fps = 1.0 / max(cur_time - prev_time, 1e-9)
        prev_time = cur_time

        # ── Draw UI ──
        draw_volume_bar(frame, volume_pct, muted, h, w)
        draw_ui_overlay(frame, gesture_label, volume_pct, muted, fps, w, h)

        cv2.imshow("Hand Gesture Volume Controller", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == 27:
            print("Exiting...")
            break

    cap.release()
    cv2.destroyAllWindows()
    hands.close()
    print("[INFO] Cleaned up resources")


if __name__ == "__main__":
    main()
