<p align="center">
  <img src="assets/banner.svg" alt="PresenceGuard" width="100%" />
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11-0891b2?style=flat-square&logo=python&logoColor=22d3ee&labelColor=1e293b" alt="Python 3.11" />
  <img src="https://img.shields.io/badge/OpenCV-4.11-0891b2?style=flat-square&logo=opencv&logoColor=22d3ee&labelColor=1e293b" alt="OpenCV 4.11" />
  <img src="https://img.shields.io/badge/MediaPipe-0.10.21-0891b2?style=flat-square&logo=mediapipe&logoColor=22d3ee&labelColor=1e293b" alt="MediaPipe 0.10.21" />
  <img src="https://img.shields.io/badge/NumPy-%3C2.0-0891b2?style=flat-square&logo=numpy&logoColor=22d3ee&labelColor=1e293b" alt="NumPy" />
  <img src="https://img.shields.io/badge/TFLite-EfficientDet--Lite0-334155?style=flat-square&logo=tensorflow&logoColor=22d3ee&labelColor=1e293b" alt="TensorFlow Lite" />
  <img src="https://img.shields.io/badge/pyttsx3-2.98-334155?style=flat-square&labelColor=1e293b" alt="pyttsx3 2.98" />
  <img src="https://img.shields.io/badge/tests-16%20passing-0891b2?style=flat-square&labelColor=1e293b" alt="16 unit tests passing" />
</p>

PresenceGuard monitors a local webcam feed to verify that a live person is present during online meetings or classes. It combines MediaPipe Face Mesh liveness checks (natural blink, random head turn, and planar homography depth error) with EfficientDet-Lite0 phone detection, offline spoken alerts via `pyttsx3`, and CSV incident logging.

## 🎥 Demo

Demo recording will be added here shortly.

<!-- Drag and drop your MP4 into the GitHub README editor, or replace the line above with a GIF / YouTube link. -->

## ⚡ Quick Start

Requires **Python 3.11** and a webcam.

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt
```

On Linux, install `espeak-ng` for offline speech (`sudo apt install espeak-ng`).

Run the monitor:

```bash
python app.py
```

Enter a participant name when prompted. Controls inside the webcam window:

| Key | Action |
|---|---|
| `R` | Restart the liveness challenge (keeps your open-eye baseline) |
| `Q` | Quit and log any active incident duration |

Print totals from `logs/events.csv` (standalone, does not load OpenCV or MediaPipe):

```bash
python report.py
```

## 🔍 How It Works

![Frame pipeline](assets/flow.svg)

1. **Blink check:** Look toward the camera (`nose` ratio `0.34–0.66`) and blink naturally. Slow blinks (`> 0.8s`) expire cleanly; shaky blinks (`> 0.08` face-width shift) are rejected.
2. **Head turn:** Turn left or right as prompted at random. A directional HUD bar tracks progress toward `TURN = 0.10`.
3. **Depth check:** Computes normalized reprojection error from a planar homography between frontal reference landmarks and turned landmarks. Flat surfaces stay near zero; a real 3D head exceeds `MIN_DEPTH = 0.012` for 3 consecutive frames.
4. **Continuity & phone guard:** Sudden jumps or scale shifts during continuous tracking clear the baseline and restart verification. Brief tracking drops (`> 0.4s`) do not falsely trigger swap resets. Phone detection runs every `0.5s` (`score >= 0.45`) and requires 2 consecutive hits overlapping the nose tip. Re-verification triggers after `30s` without a blink.

## 📊 States & Alerts

| State | Trigger | Alert delay |
|---|---|---|
| `CHECKING` | Waiting for blink and head turn (`15s` limit) | None |
| `PRESENT` | Challenge passed | None |
| `UNVERIFIED` | Challenge not passed within `15s` | Immediate |
| `PHONE` | Confirmed phone box overlapping nose landmark | `3s` |
| `AWAY` | No face detected past `1s` grace period | `10s` |
| `CAMERA_OFF` | Unreadable, dark (`mean < 15`), or frozen (`3s`) feed | `10s` |

Active alerts repeat every `30s`. Speech subprocesses do not overlap if a previous alert is still playing.

## 🗂️ Repository Layout

```text
presence-guard/
├── app.py            camera loop, Face Mesh, HUD overlay, speech, CSV logging
├── liveness.py       EAR blink check, nose turn tracking, homography depth score
├── monitor.py        state transitions, alert timers, challenge retry
├── phone.py          EfficientDet-Lite0 cell-phone bounding-box detector
├── report.py         standalone summary reader for logs/events.csv
├── test_monitor.py   16 unit tests using synthetic 3D and flat landmark clouds
├── assets/           banner.svg and flow.svg
└── requirements.txt  pinned dependencies
```

## ✅ Testing

```bash
python -m unittest -v
```

16 synthetic unit tests cover blink thresholds, centering bounds, slow/shaky blink rejection, tracking-gap tolerance, flat-picture rejection (tilted up to 35 degrees: max nose shift `0.057`, depth `< 0.001`), real 3D turns, retry handling, and alert timers.

| Manual Check | Expected | Result |
|---|---|---|
| Blink, then turn in prompted direction | `PRESENT` | Pending demo |
| Show a face photo on a phone | `PHONE` or `UNVERIFIED` | Pending demo |
| Step out of frame for `10s` | `AWAY` alert | Pending demo |
| Cover camera for `10s` | `CAMERA_OFF` alert | Pending demo |

If a real head turn consistently stays below threshold on a specific webcam, tune `TURN` or `MIN_DEPTH` in `liveness.py`.

## ⚠️ Limitations

- Verifies liveness only, not identity; the displayed name is entered at launch.
- A live video call or person mimicking the prompts can still pass.
- Very smooth swaps to a still photo can remain `PRESENT` until the `30s` re-check.
- Heavy backlighting, glasses glare, or partial phone occlusion can reduce accuracy.
- Monitors a single face from the local webcam and does not hook into meeting clients.
- First launch downloads `efficientdet_lite0.tflite` (~4.6 MB) into the project root (gitignored).

## 🔒 Privacy

Frames are processed strictly in memory and never saved or transmitted. Only the entered name, state, timestamp, and duration are written to `logs/events.csv`. Obtain participant consent before monitoring and treat alerts as signals rather than proof.

## 👤 Author

- **Ayush Raj** (`24a12res897`) — `ayush_24a12res897@iitp.ac.in`
- PBEL Virtual Internship in Artificial Intelligence (`PBEL/MICR0/2026/007`)

## 📚 References

- [OpenCV Documentation](https://docs.opencv.org)
- [MediaPipe](https://github.com/google-ai-edge/mediapipe)
- [pyttsx3](https://github.com/nateshmbhat/pyttsx3)
