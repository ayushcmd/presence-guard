![PresenceGuard banner](assets/banner.svg)

# PresenceGuard

A lightweight webcam monitor for online meetings and classes. It checks that a live person is in front of the camera and speaks an alert, using the participant's name, when not.

## Author

- Name: Ayush Raj
- Roll number: 24a12res897
- Email: ayush_24a12res897@iitp.ac.in
- Program: PBEL Virtual Internship in Artificial Intelligence
- Internship ID: PBEL/MICR0/2026/007

## Problem statement

In online meetings and classes, a participant may switch off the camera, walk away, or place a still picture in front of the camera. A host cannot easily watch for this while presenting.

## Purpose

To notice these situations automatically, announce them by name, and keep a simple record of how long each one lasted. The project applies computer vision (week 7 of the internship) to an everyday problem.

## Features

| State | Meaning | Spoken alert |
|---|---|---|
| CHECKING | Waiting for the liveness challenge | None |
| PRESENT | Challenge passed | None |
| UNVERIFIED | Challenge not passed in 15 seconds, possibly a photo | At once |
| PHONE | Face inside a detected mobile phone | After 3 seconds |
| AWAY | No face in the frame | After 10 seconds |
| CAMERA_OFF | Frame is dark, frozen or unreadable | After 10 seconds |

Alerts repeat every 30 seconds. Finished problem episodes are saved to `logs/events.csv`, and `python report.py` totals them.

## How it works

![Processing flow](assets/flow.svg)

1. **Blink:** look straight and blink. Slow blinks, or blinks while the head is moving, are ignored.
2. **Head turn:** turn left or right, chosen at random, as shown on screen.
3. **Depth check:** a homography (flat-surface transform) is fitted between the frontal and turned landmarks. A flat picture fits it closely; a head with depth fits less well.
4. **Continuity:** a sudden jump or size change of the face restarts verification, as does 30 seconds without a blink.

## Tech stack

| Tool | Use |
|---|---|
| Python 3.11 | Language |
| OpenCV | Camera, display, homography |
| MediaPipe | Face landmarks and phone detection (pre-trained) |
| NumPy | Geometry |
| pyttsx3 | Offline text to speech |

## Project structure

```
PresenceGuard/
  app.py            camera loop, display, voice and logging
  liveness.py       blink, head turn, depth and continuity checks
  monitor.py        presence states and alert timers
  phone.py          mobile phone detector
  report.py         summary of logged events
  test_monitor.py   unit tests
  assets/           banner and flow diagrams
  requirements.txt  dependencies
```

## Installation

1. Install Python 3.11.
2. Open a terminal in the project folder and create a virtual environment:
   `python -m venv .venv`
3. Activate it. Windows: `.venv\Scripts\activate`. Linux or macOS: `source .venv/bin/activate`
4. Run `pip install -r requirements.txt`
5. Linux only: `sudo apt install espeak-ng` for the voice.

## Usage

Run `python app.py`, type your name, press `R` to retry the liveness check if needed, and press `Q` in the video window to quit.

## Testing

Run `python -m unittest`. The 16 tests use synthetic face points, not a camera.

In a simulation, one photo of a face on a phone was tilted by up to 35–45 degrees. The nose measure changed by at most 0.057, while a head turn requires 0.10.

| Manual check | Expected | Result |
|---|---|---|
| Blink, then turn as asked | PRESENT | Not yet tested |
| Show a photo on a phone | PHONE or UNVERIFIED | Not yet tested |
| Leave the frame for 10 seconds | AWAY alert | Not yet tested |
| Cover the camera for 10 seconds | CAMERA_OFF alert | Not yet tested |

The screen shows live `face`, `eye`, `nose`, `turn`, and `depth` feedback with a progress bar during the challenge. Press `R` to restart the challenge at any time. If a real head turn never passes, lower `MIN_DEPTH` or `TURN` in `liveness.py`.

## Limitations

- It does not recognise whose face it is. The name is the one typed at start.
- A video or live call showing a person who follows the instructions could pass.
- Someone swapping in a picture very smoothly may stay PRESENT until the next verification.
- Phone detection can miss some phones. Poor light and glasses can affect blinks.
- It watches one face from the local webcam and does not connect to meeting apps.
- The first run needs internet to download the phone model.

## Privacy and consent

Video is processed on the computer and is not saved or uploaded. Only the name, event type, time and duration are logged. Tell people they are being monitored and get their agreement. Treat alerts as hints, not proof of misconduct.

## Future scope

- Screen capture to work alongside Zoom, Google Meet and Microsoft Teams
- Several participants with name labels read by OCR
- Official platform integration
- A report dashboard

## References

- OpenCV documentation: https://docs.opencv.org
- MediaPipe: https://github.com/google-ai-edge/mediapipe
- pyttsx3: https://github.com/nateshmbhat/pyttsx3