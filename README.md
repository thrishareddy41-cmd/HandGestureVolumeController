# Hand Gesture Volume Controller

Control your system volume using hand gestures — no keyboard or mouse needed.

## Tech Stack
- **OpenCV** — webcam capture & UI rendering
- **MediaPipe** — real-time hand landmark detection
- **NumPy** — distance-to-volume mapping

---

## Setup

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

For **Windows** (native volume control):
```bash
pip install pycaw comtypes
```

For **Linux** (ensure one of these is installed):
```bash
sudo apt install alsa-utils       # for amixer
# OR
sudo apt install pulseaudio-utils  # for pactl
```

---

### 2. Run the app

```bash
python gesture_volume_controller.py
```

---

## Gesture Controls

| Gesture | Action |
|---|---|
| 👌 **Pinch** (thumb + index finger distance) | Controls volume (spread = louder, close = quieter) |
| ✊ **Fist** (0–1 fingers up) | Toggle mute/unmute |
| 🖐 **Open Palm** (all 5 fingers up) | Force unmute |
| `Q` or `ESC` | Quit |

---

## How It Works

```
Webcam Frame
     │
     ▼
MediaPipe Hands  ──►  21 Hand Landmarks (x, y, z)
     │
     ▼
Gesture Detection
  ├── Pinch distance  ──►  np.interp()  ──►  Volume %  ──►  set_volume()
  ├── Fist (≤1 finger)──►  Toggle mute
  └── Open palm       ──►  Force unmute
     │
     ▼
OpenCV UI (volume bar, gesture label, FPS, skeleton overlay)
```

---

## Project Structure

```
hand_gesture_volume/
├── gesture_volume_controller.py   ← Main script
├── requirements.txt
└── README.md
```

---

## Customization

Inside `gesture_volume_controller.py`, you can tweak:

```python
PINCH_MIN = 30    # pixel distance = 0% volume
PINCH_MAX = 250   # pixel distance = 100% volume
```

Increase `PINCH_MAX` if your hand is far from the camera.

---

## Troubleshooting

| Issue | Fix |
|---|---|
| Webcam not opening | Check if another app is using it |
| Volume not changing on Linux | Install `amixer` or `pactl` |
| Low FPS | Reduce resolution in `cap.set()` calls |
| Jittery volume | Increase `min_tracking_confidence` value |
